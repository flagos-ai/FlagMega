# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate provider and multi-phase encoder for fused routed NVFP4 MoE MLP regions."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace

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
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer, _scalar_expression
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.moe.codegen.triton.select import _bank_component_offset
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, logical_type


@register_fused_region_provider("routed_nvfp4_mlp")
def propose_routed_nvfp4_mlp(node: Node, context, hint: Mapping[str, object]):
    """Select an SM120 compact or prefill W4A4 FP4 multi-phase MoE implementation."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    x_t = logical_type(context.module.node_map[node.inputs[0]].type)
    tokens_dim = x_t.shape[0]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    k = int(hint["hidden_size"])
    inter = int(hint["intermediate_size"])
    experts = int(hint["experts"])
    top_k = int(hint["top_k"])
    bank_id = str(hint["bank_id"])
    gate_off, slot_bytes = _bank_component_offset(context.module, bank_id, 0)
    up_off, _ = _bank_component_offset(context.module, bank_id, 1)
    down_off, _ = _bank_component_offset(context.module, bank_id, 2)
    if slot_bytes <= 0:
        return None
    candidates = context.implementations("routed_nvfp4_mlp", node=node)
    if not candidates:
        return None
    problem = ScheduleProblem(
        "grouped_matmul", m=m_max, n=inter, k=k, dtype=DType.BFLOAT16,
        weight_encoding="nvfp4", activation_encoding="nvfp4",
    )
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: c.contract.get("weight_encoding") == "nvfp4",
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    params = {
        "bank_id": bank_id,
        "experts": experts,
        "top_k": top_k,
        "hidden_size": k,
        "intermediate_size": inter,
        "gate_offset": gate_off,
        "up_offset": up_off,
        "down_offset": down_off,
        "slot_bytes": slot_bytes,
        "layer_id": int(hint["layer_id"]) if hint.get("layer_id") is not None else None,
        "has_layer_id_input": bool(hint.get("has_layer_id_input", False)),
        "has_shared_gate": bool(hint.get("has_shared_gate", False)),
        "has_residual": bool(hint.get("has_residual", False)),
        "project_shared_gate": bool(hint.get("project_shared_gate", False)),
        "tile_m": rule.candidate.tile_m,
        "tile_n": rule.candidate.tile_n,
        "tile_k": rule.candidate.tile_k,
        "num_stages": rule.candidate.num_stages,
        "compute_num_warps": rule.candidate.num_warps,
        "kernel_scheme": impl.contract.get("kernel_scheme"),
        "sm_count": max(1, int(hardware.compute.count)),
    }
    if params["kernel_scheme"] in ("nvfp4_moe_compact", "nvfp4_moe_prefill"):
        _, down_rule = select_scheduled_implementation(
            hardware, (impl,), replace(problem, n=k, k=inter, fusion_role="routed_nvfp4_down"),
            allow_portable=False,
        )
        if down_rule is None:
            return None
        down = down_rule.candidate
        params.update({
            "gate_maxnreg": rule.candidate.maxnreg or 0,
            "quant_rows": int(rule.extra_param("quant_rows_per_cta", 4)),
            "down_ctas_per_sm": int(down_rule.extra_param("ctas_per_sm", 4)),
            "down_tile_m": down.tile_m,
            "down_tile_n": down.tile_n,
            "down_tile_k": down.tile_k,
            "down_num_stages": down.num_stages,
            "down_num_warps": down.num_warps,
            "down_maxnreg": down.maxnreg or 0,
        })
    if params["kernel_scheme"] == "nvfp4_moe_prefill":
        atomic = os.environ.get("FLAGMEGA_MOE_PREFILL_DOWN_ATOMIC", "s32")
        if atomic not in ("s32", "bf16x2"):
            raise ValueError("FLAGMEGA_MOE_PREFILL_DOWN_ATOMIC must be s32 or bf16x2.")
        params["down_bf16_atomic"] = atomic == "bf16x2"
    return _proposal((context.configure_implementation(impl, semantic_parameters=params),))


@register_builtin_family_encoder("routed_nvfp4_mlp")
def routed_nvfp4_mlp_call(raw) -> dict[str, object]:
    params = raw["parameters"]
    x_buf = raw["inputs"][0]["buffers"][0]
    ids_buf = raw["inputs"][1]["buffers"][0]
    scores_buf = raw["inputs"][2]["buffers"][0]
    stage_buf, slots_buf, resident_buf, cold_buf = raw["inputs"][3]["buffers"][:4]
    out_buf = raw["outputs"][0]["buffers"][0]
    m_cap = _static_shape(out_buf["abi"], "local_capacity_shape")[0]
    tokens = emit_active_extent(out_buf["abi"], 0)
    out_dtype = _triton_dtype(str(out_buf["abi"]["scalar_dtype"]))
    experts = int(params["experts"])
    top_k = int(params["top_k"])
    k = int(params["hidden_size"])
    inter = int(params["intermediate_size"])
    warps = int(params.get("compute_num_warps", 4))
    has_shared = bool(params.get("has_shared_gate", False)) and len(raw["inputs"]) >= 8
    shared_out_buf = raw["inputs"][6]["buffers"][0] if has_shared else None
    shared_gate_buf = raw["inputs"][7]["buffers"][0] if has_shared else None
    residual = raw["inputs"][8]["buffers"][0] if params.get("has_residual") else None
    compact = params.get("kernel_scheme") == "nvfp4_moe_compact"
    common = {
        "x_ptr": _pointer(x_buf),
        "x_stride": x_buf["abi"]["scalar_storage_strides"][0],
        "ids_ptr": _pointer(ids_buf),
        "scores_ptr": _pointer(scores_buf),
        "stage_ptr": _pointer(stage_buf),
        "slots_ptr": _pointer(slots_buf),
        "resident_ptr": _pointer(resident_buf),
        "cold_ptr": _pointer(cold_buf),
        "out_ptr": _pointer(out_buf),
        "out_stride": out_buf["abi"]["scalar_storage_strides"][0],
        "shared_out_ptr": _pointer(shared_out_buf) if shared_out_buf is not None else "None",
        "shared_gate_ptr": _pointer(shared_gate_buf) if shared_gate_buf is not None else "None",
        "shared_out_stride": shared_out_buf["abi"]["scalar_storage_strides"][0] if shared_out_buf is not None else 0,
        "shared_gate_stride": shared_gate_buf["abi"]["scalar_storage_strides"][0] if shared_gate_buf is not None else 1,
        "has_shared_gate": has_shared,
        "project_shared_gate": bool(params.get("project_shared_gate")),
        "residual_ptr": _pointer(residual) if residual is not None else "None",
        "residual_stride": residual["abi"]["scalar_storage_strides"][0] if residual is not None else 0,
        "tokens": tokens,
        "out_dtype": out_dtype,
        "experts": experts,
        "top_k": top_k,
        "k": k,
        "inter": inter,
        "gate_off": int(params["gate_offset"]),
        "up_off": int(params["up_offset"]),
        "down_off": int(params["down_offset"]),
        "slot_bytes": int(params["slot_bytes"]),
        "tile_m": int(params["tile_m"]),
        "tile_n": int(params["tile_n"]),
        "tile_k": int(params["tile_k"]),
        "num_stages": int(params["num_stages"]),
        "moe_offsets_ptr": _pointer(_buffer(raw, "workspaces", "moe_offsets")),
        "moe_sorted_tok_ptr": _pointer(_buffer(raw, "workspaces", "moe_sorted_tok")),
        "moe_sorted_route_ptr": _pointer(_buffer(raw, "workspaces", "moe_sorted_route")),
        "moe_a_codes_ptr": _pointer(_buffer(raw, "workspaces", "moe_a_codes")),
        "moe_a_scales_ptr": _pointer(_buffer(raw, "workspaces", "moe_a_scales")),
        "moe_a_globals_ptr": _pointer(_buffer(raw, "workspaces", "moe_a_globals")),
        "moe_act_codes_ptr": _pointer(_buffer(raw, "workspaces", "moe_act_codes")),
        "moe_act_scales_ptr": _pointer(_buffer(raw, "workspaces", "moe_act_scales")),
        "moe_parts_ptr": _pointer(_buffer(raw, "workspaces", "moe_parts")),
    }
    sm_count = max(1, int(params.get("sm_count", 36)))
    down_warps = int(params.get("down_num_warps", warps))
    gate_cap = int(params.get("gate_maxnreg", 0)) or None
    down_cap = int(params.get("down_maxnreg", 0)) or None
    if compact:
        gate_grid = (4 * sm_count, 1, 1)
        down_grid = (int(params.get("down_ctas_per_sm", 4)) * sm_count, 1, 1)
        return {
            **common,
            "gate_warps": warps,
            "down_warps": down_warps,
            "down_tile_m": int(params.get("down_tile_m", params["tile_m"])),
            "down_tile_n": int(params.get("down_tile_n", 64)),
            "down_tile_k": int(params.get("down_tile_k", 256)),
            "down_num_stages": int(params.get("down_num_stages", 2)),
            "moe_expert_bases_ptr": _pointer(_buffer(raw, "workspaces", "moe_expert_bases")),
            "moe_unique_count_ptr": _pointer(_buffer(raw, "workspaces", "moe_unique_count")),
            "native_phases": (
                ("plan_quant_x", (17, 1, 1), 4, None),
                ("res_gate_up", gate_grid, warps, gate_cap),
                ("res_down", down_grid, down_warps, down_cap),
                ("cold_gate_up", gate_grid, warps, gate_cap),
                ("cold_down", down_grid, down_warps, down_cap),
                ("combine", (64, 1, 1), 4, None),
            ),
        }
    max_blocks = max(3, -(-(m_cap * top_k) // 512))
    has_layer_id_input = bool(params.get("has_layer_id_input", False))
    layer_id_attr = params.get("layer_id")
    layer_expr: int | str | None = (
        _scalar_expression(raw["inputs"][-1]["buffers"][0])
        if has_layer_id_input
        else (int(layer_id_attr) if layer_id_attr is not None else None)
    )
    tile_n = int(params["tile_n"])
    gate_tiles = -(-inter // tile_n)
    down_tile_n = int(params["down_tile_n"])
    down_tiles = -(-k // down_tile_n)

    def _stage_extra(
        stage_phase: int, *, flat_resident_grid: tuple[int, int, int] | None = None,
    ) -> dict[str, object] | None:
        if layer_expr is None:
            return None
        extra: dict[str, object] = {
            "cold_stage_phase": stage_phase,
            "grouped_layer": layer_expr,
            "grouped_layer_operand": has_layer_id_input,
            "grouped_experts": experts,
        }
        if flat_resident_grid is not None:
            extra["resident_gate_grid"] = flat_resident_grid
        return extra

    flat_grid = (4 * sm_count, 1, 1)
    max_gate_row_tiles = -(-(m_cap * top_k) // int(params["tile_m"])) + experts - 1
    resident_gate_grid = (max_gate_row_tiles * gate_tiles, 1, 1)
    resident_down_grid = (max_gate_row_tiles * down_tiles, 1, 1)
    return {
        **common,
        "max_blocks": max_blocks,
        "down_bf16_atomic": bool(params.get("down_bf16_atomic")),
        "down_tile_m": int(params["down_tile_m"]),
        "down_tile_n": down_tile_n,
        "down_tile_k": int(params["down_tile_k"]),
        "down_num_stages": int(params["down_num_stages"]),
        "down_num_warps": down_warps,
        "gate_num_warps": warps,
        "moe_counts_ptr": _pointer(_buffer(raw, "workspaces", "moe_counts")),
        "moe_block_offs_ptr": _pointer(_buffer(raw, "workspaces", "moe_block_offs")),
        "moe_expert_slots_ptr": _pointer(_buffer(raw, "workspaces", "moe_expert_slots")),
        "native_phases": (
            ("count", (sm_count, 1, 1), 4, None),
            ("prefix", (1, 1, 1), 4, None, _stage_extra(1)),
            ("scatter", (sm_count, 1, 1), 4, None),
            ("quant_x", flat_grid, 4, None),
            ("gate_up", (gate_tiles, experts, 1), warps, gate_cap,
             _stage_extra(4, flat_resident_grid=resident_gate_grid)),
            ("down", (down_tiles, experts, 1), down_warps, down_cap,
             _stage_extra(6, flat_resident_grid=resident_down_grid)),
            ("combine", flat_grid, 4, None),
        ),
    }


from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (  # noqa: E402
    register_workspace_calculator,
)


@register_workspace_calculator("routed_nvfp4_mlp")
def _reserve_routed_nvfp4_workspaces(*, variant, module, node, candidate, workspace, **_):
    from flagmega.ir import DType
    from flagmega.ir.types.distributed_inference import tensor_of

    params = candidate.parameters
    x_t = tensor_of(module.node_map[node.inputs[0]].type)
    tok_dim = x_t.shape[0]
    m_max = tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1)
    k = int(params["hidden_size"])
    inter = int(params["intermediate_size"])
    experts = int(params["experts"])
    top_k = int(params["top_k"])
    workspace("moe_a_codes", DType.UINT8, (tok_dim, k // 2), 128)
    workspace("moe_a_scales", DType.UINT8, (tok_dim, k // 16), 128)
    workspace("moe_a_globals", DType.FLOAT32, (tok_dim,), 128)
    workspace("moe_act_codes", DType.UINT8, (tok_dim, top_k, inter // 2), 128)
    workspace("moe_act_scales", DType.UINT8, (tok_dim, top_k, inter // 16), 128)
    if variant == "sm120_compact_m8":
        workspace("moe_parts", DType.BFLOAT16, (tok_dim, top_k, k), 128)
        workspace("moe_offsets", DType.INT32, (385,), 128)
        workspace("moe_sorted_tok", DType.INT32, (128,), 128)
        workspace("moe_sorted_route", DType.INT32, (128,), 128)
        workspace("moe_expert_bases", DType.INT64, (128,), 128)
        workspace("moe_unique_count", DType.INT32, (2,), 128)
    else:
        accum_dtype = DType.BFLOAT16 if params.get("down_bf16_atomic") else DType.INT32
        workspace("moe_parts", accum_dtype, (tok_dim, k), 128)
        max_blocks = max(3, -(-(m_max * top_k) // 512))
        workspace("moe_counts", DType.INT32, (experts, max_blocks), 128)
        workspace("moe_block_offs", DType.INT32, (experts, max_blocks), 128)
        workspace("moe_offsets", DType.INT32, (experts + 1,), 128)
        workspace("moe_expert_slots", DType.INT64, (experts,), 128)
        workspace("moe_sorted_tok", DType.INT32, (tok_dim, top_k), 128)
        workspace("moe_sorted_route", DType.INT32, (tok_dim, top_k), 128)
