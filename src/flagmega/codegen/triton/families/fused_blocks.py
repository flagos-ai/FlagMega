# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Call encoders for portable fused pointwise, norm, RoPE, and SwiGLU blocks."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import TYPE_CHECKING

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_row_tile, uses_fixed_tensor_tiles
from flagmega.codegen.triton.families.norm import _single_owner_multi_cta
from flagmega.codegen.triton.families.quantized_matmul import quantized_weight_parameters
from flagmega.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir import DType, Node, QuantizedTensorType, TupleType, logical_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import ceil_div
from flagmega.ir.types.distributed_inference import tensor_of

if TYPE_CHECKING:
    from flagmega.codegen.triton.families.selection.core import TritonCandidateContext, TritonCandidateProposal


def _arg(raw, index: int):
    return raw["inputs"][index]["buffers"][0]


def _out(raw, index: int = 0):
    return raw["outputs"][index]["buffers"][0]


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


def norm_rope_call(raw) -> dict[str, object]:
    value = _arg(raw, 0)
    weight = _arg(raw, 1)
    table = _arg(raw, 2)
    result = _out(raw, 0)
    _, heads, head_dim = _static_shape(value["abi"], "local_capacity_shape")
    half = head_dim // 2
    attrs = raw.get("semantic_attrs", {})
    out_dtype = _triton_dtype(result["abi"]["scalar_dtype"])
    table_dtype = _triton_dtype(table["abi"]["scalar_dtype"])
    work_dtype = out_dtype if attrs.get("round_products", False) else table_dtype
    row_stride = value["abi"]["scalar_storage_strides"][0]
    head_stride = value["abi"]["scalar_storage_strides"][1]
    out_row_stride = result["abi"]["scalar_storage_strides"][0]
    interleaved = bool(attrs.get("interleaved", False))
    packed_bf16 = (
        interleaved
        and out_dtype == "tl.bfloat16"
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
        "half": half,
        "tile_h": min(32, _next_power_of_two(heads)),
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
        "out_dtype": out_dtype,
    }


def gated_residual_add_call(raw) -> dict[str, object]:
    res = _arg(raw, 0)
    branch = _arg(raw, 1)
    gate = _arg(raw, 2)
    dst = _out(raw, 0)
    _, width = _static_shape(dst["abi"], "local_capacity_shape")
    tile_n = int(raw.get("parameters", {}).get("tile_n", min(1024, _next_power_of_two(width))))
    return {
        "res": _pointer(res),
        "branch": _pointer(branch),
        "gate": _pointer(gate),
        "result": _pointer(dst),
        "rows": emit_active_extent(dst["abi"], 0),
        "width": width,
        "tile_n": tile_n,
        "tiles_per_row": -(-width // tile_n),
        "out_dtype": _triton_dtype(dst["abi"]["scalar_dtype"]),
    }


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


class Conv2dCandidateProvider:
    op_names = frozenset({"nn.conv2d"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.families.selection.core import propose_ragged

        val = tensor_of(context.module.node_map[node.inputs[0]].type)
        weight = tensor_of(context.module.node_map[node.inputs[1]].type)
        out = tensor_of(node.type)
        out_h, out_w, cout = (d.fixed_value for d in out.shape)
        kh, kw, cin, _ = (d.fixed_value for d in weight.shape)
        m = out_h * out_w
        k_total = kh * kw * cin
        candidates = context.implementations("conv2d", node=node)
        by_variant = {impl.variant: impl for impl in candidates}
        hardware = getattr(context.target, "hardware", None)
        legal: list[str] = []
        for impl in candidates:
            if impl.variant in ("portable", "local"):
                continue
            req = impl.contract.get("requires_feature")
            if hardware is not None and (req is None or hardware.supports(req)) and val.dtype == DType.BFLOAT16:
                legal.append(impl.variant)
        portable_impl = by_variant.get("portable") or by_variant.get("local")
        if portable_impl is not None:
            legal.append(portable_impl.variant)
        rule = (
            lookup_schedule_rule(
                hardware,
                ScheduleProblem("conv2d", m=m, n=cout, k=k_total, dtype=val.dtype),
                allowed_variants=tuple(legal),
            )
            if hardware is not None and legal
            else None
        )
        if rule is not None and rule.variant in by_variant and rule.variant not in ("portable", "local"):
            bm = rule.candidate.tile_m
            bn = rule.candidate.tile_n
            bk = 32 if (rule.candidate.tile_k >= 32 and cin % 32 == 0) else 16
            work = -(-m // bm) * -(-cout // bn)
            return propose_ragged(
                node, context, "conv2d", work,
                implementations=(by_variant[rule.variant],),
                semantic_parameters={
                    "conv_bm": bm, "conv_bn": bn, "conv_bk": bk,
                    "conv_num_stages": rule.candidate.num_stages,
                    "compute_num_warps": rule.candidate.num_warps,
                },
            )
        if portable_impl is None:
            return None
        bm, bn = 32, min(64, _next_power_of_two(cout))
        return propose_ragged(
            node, context, "conv2d", -(-m // bm) * -(-cout // bn),
            implementations=(portable_impl,),
            semantic_parameters={"conv_bm": bm, "conv_bn": bn, "compute_num_warps": 4},
        )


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
    bk = int(params.get("conv_bk", 32 if cin % 32 == 0 else 16))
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
        if kind == "swiglu":
            return self._propose_tiled_region(node, context, "swiglu", 2048)
        if kind == "gated_residual_add":
            return self._propose_tiled_region(node, context, "gated_residual_add", 1024)
        if kind == "gated_residual_norm":
            return self._propose_row_region(node, context, "gated_residual_norm", tuple_out=True)
        if kind == "paired_glu":
            return self._propose_paired_glu(node, context)
        if kind == "quantize_nvfp4":
            return self._propose_quantize_nvfp4(node, context, hint)
        if kind in ("quantize_q8_1", "rms_norm_q8_1", "add_rms_norm_q8_1"):
            return self._propose_quantize_q8_1(node, context, kind, hint)
        return None

    def _propose_rms_norm_region(self, node: Node, context: TritonCandidateContext):
        from flagmega.codegen.triton.families.selection.core import _default_proposal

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
        from flagmega.codegen.triton.families.selection.core import propose_ragged

        impls = context.implementations(family, node=node)
        if not impls or (tuple_out and not isinstance(node.type, TupleType)):
            return None
        out_t = logical_type(node.type.fields[0]) if tuple_out else logical_type(node.type)
        return propose_ragged(node, context, family, out_t.shape[0], implementations=(impls[0],))

    def _propose_tiled_region(self, node: Node, context: TritonCandidateContext, family: str, max_tile: int):
        from flagmega.codegen.triton.families.selection.core import propose_ragged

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
        from flagmega.codegen.triton.families.selection.core import propose_ragged

        hardware = getattr(context.target, "hardware", None)
        if hardware is None or not hardware.supports("dp4a"):
            return None
        impls = context.implementations("quantized_matmul", node=node)
        glu_impl = next((impl for impl in impls if "paired_glu" in impl.contract.get("fusion_kinds", ())), None)
        if glu_impl is None:
            return None
        x_node, wg_node = context.module.node_map[node.inputs[0]], context.module.node_map[node.inputs[1]]
        lhs_shape = (
            x_node.type.shape if isinstance(x_node.type, QuantizedTensorType) else logical_type(x_node.type).shape
        )
        out = logical_type(node.type)
        tokens_dim, width_dim = out.shape
        k, width = lhs_shape[1].fixed_value, width_dim.fixed_value
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        glu_rule = lookup_schedule_rule(
            hardware,
            ScheduleProblem(
                "matmul", m=m_max, n=width, k=k, dtype=DType.BFLOAT16,
                weight_encoding="iq4_xs", activation_encoding="q8_1", fusion_role="gate_up_glu",
            ),
            allowed_variants=(glu_impl.variant,),
        )
        if glu_rule is None or glu_rule.variant != glu_impl.variant:
            return None
        req_tile, num_warps = glu_rule.candidate.tile_n, glu_rule.candidate.num_warps
        tile_n = next((t for t in (req_tile, 8, 4, 2, 1) if width % t == 0 and t <= req_tile and t >= num_warps), None)
        if tile_n is None or tile_n % num_warps != 0:
            return None
        params = {
            **quantized_weight_parameters(wg_node),
            "kernel_scheme": glu_impl.contract.get("kernel_scheme", "dp4a_q8_glu"),
            "dp4a_tile_n": tile_n, "dp4a_num_warps": num_warps, "compute_num_warps": num_warps,
            "simt_k128_order": bool(glu_rule.extra_param("simt_k128_order", k <= 6144)),
            "task_mapping": TaskLaunchRecipe(tokens_dim * (width // tile_n), 1, "ordinary").to_data(),
        }
        if glu_rule.candidate.maxnreg is not None:
            params["maxnreg"] = glu_rule.candidate.maxnreg
        return propose_ragged(
            node, context, "quantized_matmul", tokens_dim * (width // tile_n),
            implementations=(glu_impl,), semantic_parameters=params,
        )

    def _propose_quantize_nvfp4(self, node: Node, context: TritonCandidateContext, hint: Mapping[str, object]):
        from flagmega.codegen.triton.families.selection.core import propose_ragged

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
        from flagmega.codegen.triton.families.selection.core import propose_ragged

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
