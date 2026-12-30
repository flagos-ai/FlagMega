# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton candidate selection and call encoding for nn.conv2d and conv_epilogue regions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import Node
from flagmega.ir.types.distributed_inference import tensor_of

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )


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


def _bind_conv2d_schedule(impl, rule, m: int, cout: int, cin: int):
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        apply_rule_launch_options,
        resolve_tile_from_ladder,
    )

    bm, bn = rule.candidate.tile_m, rule.candidate.tile_n
    ladder = impl.contract.get("tile_k_ladder", (32, 16))
    bk = resolve_tile_from_ladder(cin, rule.candidate.tile_k, ladder)
    if bk is None:
        bk = int(ladder[-1]) if ladder else 16
    work = -(-m // bm) * -(-cout // bn)
    params: dict[str, object] = {
        "conv_bm": bm,
        "conv_bn": bn,
        "conv_bk": bk,
        "conv_num_stages": rule.candidate.num_stages,
        "compute_num_warps": rule.candidate.num_warps,
        "_schedule_signature": {
            "tile_n": bn,
            "tile_k": bk,
            "num_warps": rule.candidate.num_warps,
            "maxnreg": rule.candidate.maxnreg,
        },
    }
    apply_rule_launch_options(rule, params)
    return impl, work, params


@register_triton_candidate_provider
class Conv2dCandidateProvider:
    op_names = frozenset({"nn.conv2d"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
        from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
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
            bound_impl, work, params = _bind_conv2d_schedule(impl, rule, m, cout, cin)
            return propose_ragged(
                node, context, "conv2d", work, implementations=(bound_impl,), semantic_parameters=params,
            )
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


@register_fused_region_provider("conv_epilogue")
def propose_conv_epilogue_region(node: Node, context, _hint: Mapping[str, object]):
    return Conv2dCandidateProvider().propose(node, context)


@register_builtin_family_encoder("conv2d", category="conv")
def conv2d_call(raw) -> dict[str, object]:
    value = raw["inputs"][0]["buffers"][0]
    weight = raw["inputs"][1]["buffers"][0]
    bias = raw["inputs"][2]["buffers"][0]
    has_residual = len(raw["inputs"]) == 4
    residual = raw["inputs"][3]["buffers"][0] if has_residual else None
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


__all__ = ["Conv2dCandidateProvider", "conv2d_call", "propose_conv_epilogue_region"]
