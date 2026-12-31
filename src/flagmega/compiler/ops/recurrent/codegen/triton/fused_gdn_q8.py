# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton candidate provider, workspace plan, and call encoder for fused GDN+Q8 regions."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (
    register_workspace_calculator,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, QuantizedTensorType, TupleType, type_from_data
from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type


@register_fused_region_provider("gdn_fused_q8")
def propose_gdn_fused_q8_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        is_portable_variant,
        select_scheduled_implementation,
    )

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or not isinstance(node.type, TupleType):
        return None
    q_t = node.type.fields[0]
    if not isinstance(q_t, QuantizedTensorType):
        return None
    rows = int(hint.get("rows", 1))
    num_value_heads = int(hint.get("num_value_heads", 0))
    key_dim = int(hint.get("key_head_dim", 0))
    value_dim = int(hint.get("value_head_dim", 0))
    if not (1 <= rows <= 16) or key_dim != 128 or value_dim != 128 or num_value_heads <= 0:
        return None
    candidates = context.implementations("gdn_fused_q8", node=node)
    problem = ScheduleProblem("recurrent", m=rows, n=value_dim, k=key_dim, dtype=DType.BFLOAT16)
    impl, rule = select_scheduled_implementation(
        hardware,
        candidates,
        problem,
        predicate=lambda c: "gdn_fused_q8" in c.contract.get("fusion_kinds", ()),
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    tile_v = int(rule.candidate.tile_n)
    if value_dim % tile_v != 0:
        return None
    core_cap = int(rule.candidate.maxnreg) if rule.candidate.maxnreg is not None else (64 if rows == 1 else 128)
    params: dict[str, object] = {
        "value_tile": tile_v,
        "compute_num_warps": int(rule.candidate.num_warps),
        "prep_num_warps": int(rule.candidate.num_warps),
        "prep_maxnreg": min(96, core_cap),
        "core_maxnreg": core_cap,
        "maxnreg": core_cap,
    }
    return _proposal((context.configure_implementation(impl, semantic_parameters=params),))


@register_workspace_calculator("gdn_fused_q8")
def _reserve_gdn_fused_q8_workspaces(*, node, workspace, **_):
    hint = node.attrs.get("schedule_hint") or {}
    rows = int(hint.get("rows", 1))
    conv_channels = int(hint["conv_channels"])
    num_value_heads = int(hint["num_value_heads"])
    value_dim = int(hint["value_head_dim"])
    workspace("normalized_qkv", DType.FLOAT32, (rows, conv_channels), 128)
    workspace("beta", DType.FLOAT32, (rows, num_value_heads), 128)
    workspace("gate", DType.FLOAT32, (rows, num_value_heads), 128)
    workspace("done", DType.INT32, (num_value_heads,), 128)
    workspace("core_scratch", DType.FLOAT32, (rows, num_value_heads, value_dim), 128)


def _state_ptr_with_slot(raw, input_index: int, field_index: int) -> str:
    item = raw["inputs"][input_index]
    buf = item["buffers"][field_index]
    ptr = _pointer(buf)
    state_type = item.get("type")
    if state_type is None or not is_ragged_gdn_type(type_from_data(state_type)):
        return ptr
    slots = _pointer(item["buffers"][2])
    slot_stride = buf["abi"]["scalar_storage_strides"][1]
    return f"({ptr} + tl.load({slots}).to(tl.int64) * {slot_stride})"


@register_builtin_family_encoder("gdn_fused_q8")
def gdn_fused_q8_call(raw) -> dict[str, object]:
    attrs = raw["semantic_attrs"]
    params = raw["parameters"]
    fused_ab_q8 = bool(attrs.get("fused_ab_q8", False))
    out_of_place = bool(attrs.get("out_of_place_state", False))

    # Inputs layout:
    #   fused_ab_q8=True:  (state_in, qkv, conv_weight, z, act_q8, wb_q, wa_q, a_log, dt_bias, norm_weight[, state_out])
    #   fused_ab_q8=False: (state_in, qkv, conv_weight, z, beta_in, decay_in, a_log, dt_bias, norm_weight[, state_out])
    conv_state_buf = raw["inputs"][0]["buffers"][0]
    conv_state_ptr = _state_ptr_with_slot(raw, 0, 0)
    rec_state_ptr = _state_ptr_with_slot(raw, 0, 1)
    qkv = raw["inputs"][1]["buffers"][0]
    conv_weight = raw["inputs"][2]["buffers"][0]
    z = raw["inputs"][3]["buffers"][0]

    if fused_ab_q8:
        act_packed = raw["inputs"][4]["buffers"][0]
        act_scales = raw["inputs"][4]["buffers"][1]
        b_buf = raw["inputs"][5]["buffers"][0]
        a_buf = raw["inputs"][6]["buffers"][0]
        a_log = raw["inputs"][7]["buffers"][0]
        dt_bias = raw["inputs"][8]["buffers"][0]
        norm_weight = raw["inputs"][9]["buffers"][0]
        state_out_idx = len(raw["inputs"]) - 1 if out_of_place else 0
        _, hidden_k = _static_shape(act_packed["abi"], "local_capacity_shape")
        act_packed_ptr = f"({_pointer(act_packed)}).to(tl.pointer_type(tl.uint32))"
        act_scales_ptr = _pointer(act_scales)
        act_packed_stride = act_packed["abi"]["scalar_storage_strides"][0] // 4
        act_scales_stride = act_scales["abi"]["scalar_storage_strides"][0]
    else:
        b_buf = raw["inputs"][4]["buffers"][0]
        a_buf = raw["inputs"][5]["buffers"][0]
        a_log = raw["inputs"][6]["buffers"][0]
        dt_bias = raw["inputs"][7]["buffers"][0]
        norm_weight = raw["inputs"][8]["buffers"][0]
        state_out_idx = len(raw["inputs"]) - 1 if out_of_place else 0
        hidden_k = 512
        act_packed_ptr = "None"
        act_scales_ptr = "None"
        act_packed_stride = 0
        act_scales_stride = 0

    conv_state_out_ptr = _state_ptr_with_slot(raw, state_out_idx, 0)
    rec_state_out_ptr = _state_ptr_with_slot(raw, state_out_idx, 1)

    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    packed_out, scales_out = out_bufs[0], out_bufs[1]

    rows = int(attrs["rows"])
    conv_channels = int(attrs["conv_channels"])
    num_key_heads = int(attrs["num_key_heads"])
    num_value_heads = int(attrs["num_value_heads"])
    key_dim = int(attrs["key_head_dim"])
    value_dim = int(attrs["value_head_dim"])
    value_tile = int(params.get("value_tile", 8))
    core_warps = int(params.get("compute_num_warps", 4))
    prep_warps = int(params.get("prep_num_warps", 4))
    prep_cap = params.get("prep_maxnreg", 64)
    core_cap = params.get("core_maxnreg", 64)
    conv_heads = conv_channels // key_dim
    conv_heads_per_cta = 4 if (rows >= 2 and prep_warps == 4 and conv_heads % 4 == 0) else 1
    prep_grid = num_value_heads + conv_heads // conv_heads_per_cta

    qkv_ptr = _pointer(qkv)
    conv_w_ptr = _pointer(conv_weight)
    z_ptr = _pointer(z)
    b_ptr = _pointer(b_buf)
    a_ptr = _pointer(a_buf)
    a_log_ptr = _pointer(a_log)
    dt_bias_ptr = _pointer(dt_bias)
    norm_w_ptr = _pointer(norm_weight)
    norm_qkv_ptr = _pointer(_buffer(raw, "workspaces", "normalized_qkv"))
    beta_ptr = _pointer(_buffer(raw, "workspaces", "beta"))
    gate_ptr = _pointer(_buffer(raw, "workspaces", "gate"))
    done_ptr = _pointer(_buffer(raw, "workspaces", "done"))
    scratch_ptr = _pointer(_buffer(raw, "workspaces", "core_scratch"))
    packed_out_ptr = f"({_pointer(packed_out)}).to(tl.pointer_type(tl.uint32))"
    scales_out_ptr = _pointer(scales_out)
    hist_lanes = int(conv_state_buf["abi"].get("scalar_lane_count", 1))
    round_products = bool(attrs.get("round_products", True))
    round_before_act = bool(attrs.get("round_before_activation", True))
    current_first = attrs.get("accumulation_order", "current_first") == "current_first"
    qk_norm_add = attrs.get("qk_norm_mode", "clamp") == "add"
    qk_norm_eps = repr(float(attrs.get("qk_norm_epsilon", 1e-12)))
    round_beta = bool(attrs.get("round_beta", True))
    eps_expr = repr(float(attrs.get("epsilon", 1e-6)))
    tiled_heads = attrs.get("value_head_order", "tiled") == "tiled"
    round_core = bool(attrs.get("round_core", False))
    sigmoid_only = attrs.get("output_gate") == "sigmoid"
    exact_div = bool(attrs.get("exact_div", False))
    qkv_stride = qkv["abi"]["scalar_storage_strides"][0]
    z_stride = z["abi"]["scalar_storage_strides"][0]
    packed_out_stride = packed_out["abi"]["scalar_storage_strides"][0] // 4
    scales_out_stride = scales_out["abi"]["scalar_storage_strides"][0]

    return {
        "conv_state": conv_state_ptr,
        "conv_state_out": conv_state_out_ptr,
        "rec_state": rec_state_ptr,
        "rec_state_out": rec_state_out_ptr,
        "qkv": qkv_ptr,
        "conv_weight": conv_w_ptr,
        "z": z_ptr,
        "act_packed": act_packed_ptr,
        "act_scales": act_scales_ptr,
        "b_weight_or_in": b_ptr,
        "a_weight_or_in": a_ptr,
        "a_log": a_log_ptr,
        "dt_bias": dt_bias_ptr,
        "norm_weight": norm_w_ptr,
        "normalized_qkv": norm_qkv_ptr,
        "beta": beta_ptr,
        "gate": gate_ptr,
        "done": done_ptr,
        "core_scratch": scratch_ptr,
        "packed_out": packed_out_ptr,
        "scales_out": scales_out_ptr,
        "fused_ab_q8": fused_ab_q8,
        "hist_vector_lanes": hist_lanes,
        "round_products": round_products,
        "round_before_activation": round_before_act,
        "current_first": current_first,
        "qk_norm_add": qk_norm_add,
        "qk_norm_epsilon": qk_norm_eps,
        "round_beta": round_beta,
        "epsilon": eps_expr,
        "tiled_heads": tiled_heads,
        "round_core": round_core,
        "sigmoid_only": sigmoid_only,
        "exact_div": exact_div,
        "conv_channels": conv_channels,
        "hidden_k": hidden_k,
        "num_key_heads": num_key_heads,
        "num_value_heads": num_value_heads,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "value_tile": value_tile,
        "rows": rows,
        "prep_num_warps": prep_warps,
        "conv_heads_per_cta": conv_heads_per_cta,
        "act_packed_row_stride": act_packed_stride,
        "act_scales_row_stride": act_scales_stride,
        "qkv_row_stride": qkv_stride,
        "z_row_stride": z_stride,
        "packed_out_row_stride": packed_out_stride,
        "scales_out_row_stride": scales_out_stride,
        "native_phases": (
            ("prep", (prep_grid, 1, 1), prep_warps, prep_cap),
            ("core", (num_value_heads, value_dim // value_tile, 1), core_warps, core_cap),
        ),
        "phase_arguments": {
            "prep": (
                conv_state_ptr, conv_state_out_ptr, qkv_ptr, conv_w_ptr, norm_qkv_ptr,
                act_packed_ptr, act_scales_ptr, b_ptr, a_ptr, dt_bias_ptr, a_log_ptr,
                beta_ptr, gate_ptr, done_ptr, str(fused_ab_q8), str(hist_lanes),
                str(round_products), str(round_before_act), str(current_first),
                str(qk_norm_add), qk_norm_eps, str(round_beta),
                str(conv_channels), str(hidden_k), str(num_key_heads), str(num_value_heads),
                str(key_dim), str(rows), str(prep_warps),
                str(act_packed_stride), str(act_scales_stride), str(qkv_stride),
                str(conv_heads_per_cta),
            ),
            "core": (
                norm_qkv_ptr, beta_ptr, gate_ptr, rec_state_ptr, rec_state_out_ptr,
                scratch_ptr, done_ptr, z_ptr, norm_w_ptr, packed_out_ptr, scales_out_ptr,
                str(value_tile), str(core_warps), eps_expr, str(tiled_heads),
                str(round_core), str(sigmoid_only), str(exact_div),
                str(num_key_heads), str(num_value_heads), str(key_dim), str(value_dim),
                str(conv_channels), str(rows), str(z_stride),
                str(packed_out_stride), str(scales_out_stride),
            ),
        },
    }


__all__ = ["gdn_fused_q8_call", "propose_gdn_fused_q8_region"]
