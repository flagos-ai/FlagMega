# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Call encoders for portable fused pointwise, norm, RoPE, and SwiGLU blocks."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import TYPE_CHECKING

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.fixed_tensor_tiles import fixed_row_tile, uses_fixed_tensor_tiles
from flagmega.compiler.core.codegen.triton.families.norm import _single_owner_multi_cta
from flagmega.compiler.core.codegen.triton.families.quantized_matmul import quantized_weight_parameters
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, QuantizedTensorType, TupleType, logical_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import ceil_div
from flagmega.ir.types.distributed_inference import tensor_of

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )


def _arg(raw, index: int):
    return raw["inputs"][index]["buffers"][0]


def _out(raw, index: int = 0):
    return raw["outputs"][index]["buffers"][0]


@register_builtin_family_encoder('swiglu')
def swiglu_call(raw) -> dict[str, object]:
    src = _arg(raw, 0)
    dst = _out(raw, 0)
    _, full_w = _static_shape(src["abi"], "local_capacity_shape")
    half = full_w // 2
    tile_n = int(raw.get("parameters", {}).get("tile_n", min(2048, _next_power_of_two(half))))
    attrs = raw.get("semantic_attrs", {})
    gate_first = bool(attrs.get("gate_first", True))
    return {
        "source": _pointer(src),
        "result": _pointer(dst),
        "rows": emit_active_extent(src["abi"], 0),
        "half": half,
        "full_w": full_w,
        "tile_n": tile_n,
        "tiles_per_row": -(-half // tile_n),
        "gate_offset": 0 if gate_first else half,
        "up_offset": half if gate_first else 0,
        "out_dtype": _triton_dtype(dst["abi"]["scalar_dtype"]),
    }


@register_builtin_family_encoder('norm_rope')
def norm_rope_call(raw) -> dict[str, object]:
    value = _arg(raw, 0)
    weight = _arg(raw, 1)
    table = _arg(raw, 2)
    result = _out(raw, 0)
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


@register_builtin_family_encoder('gated_residual_add')
def gated_residual_add_call(raw) -> dict[str, object]:
    res = _arg(raw, 0)
    branch = _arg(raw, 1)
    gate = _arg(raw, 2)
    dst = _out(raw, 0)
    _, width = _static_shape(dst["abi"], "local_capacity_shape")
    tile_n = int(raw.get("parameters", {}).get("tile_n", min(1024, _next_power_of_two(width))))
    attrs = raw.get("semantic_attrs", {})
    outer_mode = bool(attrs.get("outer_mode", False))
    gate_extra = {}
    if outer_mode:
        gate_extra["gate_stride"] = int(gate["abi"]["scalar_storage_strides"][0])
        if "gate_col_offset" in attrs:
            gate_extra["gate_col_offset"] = int(attrs["gate_col_offset"])
        if "gate_out_scale" in attrs:
            gate_extra["gate_in_scale"] = repr(float(attrs["gate_in_scale"]))
            gate_extra["gate_out_scale"] = repr(float(attrs["gate_out_scale"]))
    return {
        "res": _pointer(res),
        "branch": _pointer(branch),
        "gate": _pointer(gate),
        "result": _pointer(dst),
        "rows": emit_active_extent(dst["abi"], 0),
        "width": width,
        "tile_n": tile_n,
        "tiles_per_row": -(-width // tile_n),
        "outer_mode": outer_mode,
        "streams": int(attrs.get("streams", 1)),
        "hidden": int(attrs.get("hidden", width)),
        "out_dtype": _triton_dtype(dst["abi"]["scalar_dtype"]),
        **gate_extra,
    }


@register_builtin_family_encoder('gated_residual_norm')
def gated_residual_norm_call(raw) -> dict[str, object]:
    res = _arg(raw, 0)
    branch = _arg(raw, 1)
    gate = _arg(raw, 2)
    scale = _arg(raw, 3)
    bias = _arg(raw, 4)
    out_res = _buffer(raw, "outputs", "result_0")
    out_norm = _buffer(raw, "outputs", "result_1")
    _, width = _static_shape(out_res["abi"], "local_capacity_shape")
    attrs = raw.get("semantic_attrs", {})
    return {
        "res": _pointer(res),
        "branch": _pointer(branch),
        "gate": _pointer(gate),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "out_res": _pointer(out_res),
        "out_norm": _pointer(out_norm),
        "rows": emit_active_extent(out_res["abi"], 0),
        "width": width,
        "tile": _next_power_of_two(width),
        "epsilon": repr(float(attrs.get("epsilon", 1e-6))),
        "use_mean": bool(attrs.get("use_mean", True)),
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "res_dtype": _triton_dtype(out_res["abi"]["scalar_dtype"]),
        "norm_dtype": _triton_dtype(out_norm["abi"]["scalar_dtype"]),
    }


def _balanced_warps(bm: int, bn: int, num_warps: int) -> tuple[int, int]:
    reps = [max(1, bm // 16), max(1, bn // 8)]
    wm, wn = 1, 1
    while wm * wn < num_warps:
        if reps[1] > reps[0]:
            wn *= 2
            reps[1] = max(1, reps[1] // 2)
        else:
            wm *= 2
            reps[0] = max(1, reps[0] // 2)
    return wm, wn


@register_triton_candidate_provider
class Conv2dCandidateProvider:
    op_names = frozenset({"nn.conv2d"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
        from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
            bind_conv2d_schedule,
            is_portable_variant,
            select_scheduled_implementation,
        )

        val = tensor_of(context.module.node_map[node.inputs[0]].type)
        weight = tensor_of(context.module.node_map[node.inputs[1]].type)
        out = tensor_of(node.type)
        out_h, out_w, cout = (d.fixed_value for d in out.shape)
        kh, kw, cin, _ = (d.fixed_value for d in weight.shape)
        m = out_h * out_w
        k_total = kh * kw * cin
        candidates = context.implementations("conv2d", node=node)
        hardware = getattr(context.target, "hardware", None)
        impl, rule = select_scheduled_implementation(
            hardware, candidates, ScheduleProblem("conv2d", m=m, n=cout, k=k_total, dtype=val.dtype),
        )
        if impl is not None and rule is not None and not is_portable_variant(impl.variant):
            bound_impl, work, params = bind_conv2d_schedule(impl, rule, m, cout, cin)
            return propose_ragged(node, context, "conv2d", work, implementations=(bound_impl,),
                                  semantic_parameters=params)
        portable_impl = next((c for c in candidates if is_portable_variant(c.variant)), None)
        if portable_impl is None:
            return None
        pt = hardware.policy_thresholds if hardware is not None else None
        p_params = portable_impl.parameters
        bm = int(p_params.get("conv_bm", 32))
        bn = min(int(p_params.get("conv_bn", 64)), _next_power_of_two(cout))
        bk_aligned = int(p_params.get("conv_bk", pt.conv_bk_aligned if pt is not None else 32))
        bk_fallback = int(p_params.get("conv_bk_fallback", pt.conv_bk_fallback if pt is not None else 16))
        bk = bk_aligned if cin % bk_aligned == 0 else bk_fallback
        return propose_ragged(
            node, context, "conv2d", -(-m // bm) * -(-cout // bn),
            implementations=(portable_impl,),
            semantic_parameters={"conv_bm": bm, "conv_bn": bn, "conv_bk": bk, "compute_num_warps": 4},
        )


@register_builtin_family_encoder('conv2d')
def conv2d_call(raw) -> dict[str, object]:
    value = _arg(raw, 0)
    weight = _arg(raw, 1)
    bias = _arg(raw, 2)
    has_residual = len(raw["inputs"]) == 4
    residual = _arg(raw, 3) if has_residual else None
    result = _buffer(raw, "outputs", "result")
    in_h, in_w, cin = _static_shape(value["abi"], "local_capacity_shape")
    kh, kw, _, cout = _static_shape(weight["abi"], "local_capacity_shape")
    out_h, out_w, _ = _static_shape(result["abi"], "local_capacity_shape")
    attrs = raw["semantic_attrs"]
    pad_h, pad_w = attrs["padding"]
    stride_h, stride_w = attrs["stride"]
    params = raw.get("parameters", {})
    bm = int(params.get("conv_bm", 64))
    bn = int(params.get("conv_bn", 32))
    bk_aligned = int(params.get("conv_bk", 32))
    bk_fallback = int(params.get("conv_bk_fallback", 16))
    bk = bk_aligned if cin % bk_aligned == 0 else bk_fallback
    wm, wn = _balanced_warps(bm, bn, int(params.get("compute_num_warps", 4)))
    return {
        "value": _pointer(value), "weight": _pointer(weight), "bias": _pointer(bias),
        "has_residual": has_residual, "residual": _pointer(residual) if has_residual else None,
        "result": _pointer(result),
        "in_h": in_h, "in_w": in_w, "out_h": out_h, "out_w": out_w,
        "c_in": cin, "c_out": cout, "kh": kh, "kw": kw,
        "pad_h": pad_h, "pad_w": pad_w, "stride_h": stride_h, "stride_w": stride_w,
        "bm": bm, "bn": bn, "bk": bk, "num_stages": int(params.get("conv_num_stages", 1)),
        "group_m": 4, "wm": wm, "wn": wn,
        "out_dtype": _triton_dtype(result["abi"]["scalar_dtype"]),
    }


@register_triton_candidate_provider
class FusedRegionCandidateProvider:
    """Lower verified high-level builtin.fused_region nodes to Tier-1 peak Triton kernels."""

    op_names = frozenset({"builtin.fused_region"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        hint = node.attrs.get("schedule_hint")
        if not isinstance(hint, Mapping):
            return None
        kind = hint.get("fusion_kind")
        if kind == "conv_epilogue":
            return Conv2dCandidateProvider().propose(node, context)
        if kind in ("rms_norm_silu", "rms_norm_cast", "l2_norm_scale_mul"):
            return self._propose_rms_norm_region(node, context)
        if kind == "norm_rope":
            return self._propose_row_region(node, context, "norm_rope")
        from flagmega.contracts.hardware_model import PolicyThresholds

        thresholds = getattr(getattr(context.target, "hardware", None), "policy_thresholds", None) or PolicyThresholds()
        if kind == "swiglu":
            return self._propose_tiled_region(node, context, "swiglu", thresholds.swiglu_max_tile)
        if kind == "gated_residual_add":
            return self._propose_tiled_region(node, context, "gated_residual_add", thresholds.gated_residual_max_tile)
        if kind == "gated_residual_norm":
            return self._propose_row_region(node, context, "gated_residual_norm", tuple_out=True)
        if kind == "paired_glu":
            return self._propose_paired_glu(node, context)
        if kind == "q6_k_swiglu":
            from flagmega.compiler.core.codegen.triton.families.block_quant_matmul import propose_q6_k_swiglu

            return propose_q6_k_swiglu(node, context, hint)
        if kind == "q6_k_split":
            from flagmega.compiler.core.codegen.triton.families.block_quant_matmul import propose_q6_k_split

            return propose_q6_k_split(node, context, hint)
        if kind == "quantize_nvfp4":
            return self._propose_quantize_nvfp4(node, context, hint)
        if kind == "routed_nvfp4_mlp":
            from flagmega.compiler.core.codegen.triton.families.routed_nvfp4_mlp import propose_routed_nvfp4_mlp

            return propose_routed_nvfp4_mlp(node, context, hint)
        if kind == "hc_up_collapse":
            from flagmega.compiler.core.codegen.triton.families.bindings.elementwise.hc_up_collapse import (
                propose_hc_up_collapse,
            )

            return propose_hc_up_collapse(node, context, hint)
        if kind == "hc_norm_down":
            from flagmega.compiler.core.codegen.triton.families.bindings.elementwise.hc_norm_down import (
                propose_hc_norm_down,
            )

            return propose_hc_norm_down(node, context, hint)
        if kind in ("quantize_q8_1", "rms_norm_q8_1", "add_rms_norm_q8_1"):
            return self._propose_quantize_q8_1(node, context, kind, hint)
        return None

    def _propose_rms_norm_region(self, node: Node, context: TritonCandidateContext):
        from flagmega.compiler.core.codegen.triton.families.selection.core import _default_proposal

        contract = vectorization_contract(node)
        row_tile = None
        out_tensor = tensor_of(node.type)
        if out_tensor.rank >= 2 and all(dim.is_fixed for dim in out_tensor.shape[:-1]):
            outer_rows = prod(dim.fixed_value for dim in out_tensor.shape[:-1])
            if uses_fixed_tensor_tiles(node, context) or (
                outer_rows >= 8 and _single_owner_multi_cta(node, context)
            ):
                row_tile = fixed_row_tile(outer_rows, context)
        candidates = tuple(
            context.configure_implementation(
                impl,
                semantic_parameters={
                    "vector_schedule": configured_vector_schedule(
                        contract, lowering="local_reduction", block_size=int(impl.parameters["block_size"]),
                    ),
                    **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
                },
                facts={"local_shard_reduction": True},
            )
            for impl in context.implementations("rms_norm", schedule="local", fuse_consumer=False)
        )
        return _default_proposal(context, node, "rms_norm", candidates) if candidates else None

    def _propose_row_region(self, node: Node, context: TritonCandidateContext, family: str, *, tuple_out: bool = False):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

        impls = context.implementations(family, node=node)
        if not impls or (tuple_out and not isinstance(node.type, TupleType)):
            return None
        out_t = logical_type(node.type.fields[0]) if tuple_out else logical_type(node.type)
        return propose_ragged(node, context, family, out_t.shape[0], implementations=(impls[0],))

    def _propose_tiled_region(self, node: Node, context: TritonCandidateContext, family: str, max_tile: int):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

        impls = context.implementations(family, node=node)
        if not impls:
            return None
        out_t = logical_type(node.type)
        tokens, width_dim = out_t.shape[0], out_t.shape[1]
        width = width_dim.fixed_value
        tile_n = min(max_tile, _next_power_of_two(width))
        return propose_ragged(
            node, context, family, tokens * ceil_div(width, tile_n),
            implementations=(impls[0],), semantic_parameters={"tile_n": tile_n},
        )

    def _propose_paired_glu(self, node: Node, context: TritonCandidateContext):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
        from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
            bind_dp4a_schedule,
            select_scheduled_implementation,
        )

        hardware = getattr(context.target, "hardware", None)
        if hardware is None:
            return None
        x_node, wg_node = context.module.node_map[node.inputs[0]], context.module.node_map[node.inputs[1]]
        lhs_shape = (
            x_node.type.shape if isinstance(x_node.type, QuantizedTensorType) else logical_type(x_node.type).shape
        )
        out = logical_type(node.type)
        tokens_dim, width_dim = out.shape
        k, width = lhs_shape[1].fixed_value, width_dim.fixed_value
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        weight_params = quantized_weight_parameters(wg_node)
        act_enc = x_node.type.encoding.name if isinstance(x_node.type, QuantizedTensorType) else None
        problem = ScheduleProblem(
            "matmul", m=m_max, n=width, k=k, dtype=DType.BFLOAT16,
            weight_encoding=weight_params["encoding"], activation_encoding=act_enc, fusion_role="gate_up_glu",
        )
        impl, rule = select_scheduled_implementation(
            hardware, context.implementations("quantized_matmul", node=node), problem,
            predicate=lambda c: "paired_glu" in c.contract.get("fusion_kinds", ()),
            allow_portable=False,
        )
        if impl is None or rule is None:
            return None
        bound = bind_dp4a_schedule(impl, rule, tokens_dim, width, k, weight_params, require_full_warps=True)
        if bound is None:
            return None
        bound_impl, work, params = bound
        params["task_mapping"] = TaskLaunchRecipe(work, 1, "ordinary").to_data()
        return propose_ragged(
            node, context, "quantized_matmul", work, implementations=(bound_impl,), semantic_parameters=params,
        )

    def _propose_quantize_nvfp4(self, node: Node, context: TritonCandidateContext, hint: Mapping[str, object]):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

        impls = context.implementations("quantize_nvfp4", node=node)
        if not impls or not isinstance(node.type, QuantizedTensorType):
            return None
        tokens_dim, k_dim = node.type.shape
        k = k_dim.fixed_value
        per_tensor = bool(hint.get("per_tensor_scale", False))
        rows_per_cta = int(hint.get("rows_per_cta", 8))
        groups_per_tile = int(hint.get("groups_per_tile", 32))
        quant_num_warps = int(hint.get("quant_num_warps", 4))
        work = 1 if per_tensor else ceil_div(tokens_dim, rows_per_cta) * -(-(k // 16) // groups_per_tile)
        return propose_ragged(
            node, context, "quantize_nvfp4", work, implementations=(impls[0],),
            semantic_parameters={
                "rows_per_cta": rows_per_cta, "groups_per_tile": groups_per_tile,
                "compute_num_warps": quant_num_warps, "per_tensor_scale": per_tensor,
            },
        )

    def _propose_quantize_q8_1(
        self, node: Node, context: TritonCandidateContext, kind: str, hint: Mapping[str, object],
    ):
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

        impls = context.implementations("quantize_q8_1", node=node)
        impl = next((i for i in impls if kind in i.contract.get("fusion_kinds", ())), None)
        if impl is None:
            return None
        q_t = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
        if not isinstance(q_t, QuantizedTensorType):
            return None
        tokens_dim, k_dim = q_t.shape
        k = k_dim.fixed_value
        warps = int(hint.get("compute_num_warps", 4 if kind == "quantize_q8_1" else 8))
        scheme = impl.contract.get("kernel_scheme")
        if kind == "quantize_q8_1":
            work = tokens_dim * -(-(k // 32) // (4 * warps))
            params = {"compute_num_warps": warps, "exact_div": bool(hint.get("exact_div", False))}
        else:
            work = tokens_dim
            params = {"compute_num_warps": warps}
        if scheme is not None:
            params["kernel_scheme"] = scheme
        return propose_ragged(node, context, "quantize_q8_1", work, implementations=(impl,), semantic_parameters=params)


__all__ = [
    "Conv2dCandidateProvider",
    "FusedRegionCandidateProvider",
    "conv2d_call",
    "gated_residual_add_call",
    "gated_residual_norm_call",
    "norm_rope_call",
    "swiglu_call",
]
