# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton norm q8."""

from __future__ import annotations

from flagmega.codegen.triton.renderers.common import _buffer, _checked_native_views, _static_shape
from flagmega.errors import CodegenError


def _sm120_norm_q8_call(raw):
    from math import isfinite

    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.add_rms_norm_q8_prepare import (
        activation_types,
        q8_type,
        scale_types,
        stats_type,
    )
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.dual_rms_norm_q8_prepare import dual_q8_type
    from flagmega.ir import VectorType

    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    family = raw["family"]
    warps = params["num_warps"]
    source_formal = {"add_rms_norm_q8": "source", "norm_apply_q8": "value", "dual_rms_norm_q8": "left"}.get(
        family, "input"
    )
    activation_shape = _static_shape(_buffer(raw, "inputs", source_formal)["abi"], "logical_shape")
    width = params["hidden_size"]
    if len(activation_shape) != 2 or activation_shape[0] < 1 or width <= 0 or width % 32:
        raise CodegenError("SM120 norm kernels require positive static rows and complete K32 groups.")
    rows = activation_shape[0]
    activations, stats, q8 = activation_types(rows, width), (stats_type(rows),), (q8_type(rows, width),)
    scales = scale_types(width)
    groups_per_warp = params.get("groups_per_warp", 1)
    col_share = params.get("col_share", False)
    num_stages = params.get("num_stages", 3)
    if num_stages not in (1, 3):
        raise CodegenError("SM120 norm kernels require one or three pipeline stages.")

    def view(group, formal, accepted):
        binding = _buffer(raw, group, formal)
        abi = binding["abi"]
        spec = next(
            (
                t
                for t in accepted
                if tuple(d.fixed_value for d in t.shape) == _static_shape(abi, "logical_shape")
                and (t.dtype.elem_type if isinstance(t.dtype, VectorType) else t.dtype).value == abi["scalar_dtype"]
            ),
            None,
        )
        if spec is None:
            raise CodegenError(f"SM120 norm kernel has an unsupported view for {formal!r}.")
        return binding, (spec.dtype, tuple(dim.fixed_value for dim in spec.shape))

    epsilon = attrs.get("epsilon")
    dual = attrs.get("dual_output", False)
    if family == "dual_rms_norm_q8":
        if warps not in (8, 16, 32) or width % (warps * 32) or type(params["keep_in_regs"]) is not bool:
            raise CodegenError("Invalid SM120 dual RMSNorm Q8 geometry.")
        inputs = {name: view("inputs", name, accepted)
                  for name, accepted in (("left", activations), ("left_scale", scales),
                                         ("right", activations), ("right_scale", scales))}
        outputs = {"q8": view("outputs", "result", (dual_q8_type(rows, width),))}
        aliases = ()
    elif family in {"norm_apply_q8", "norm_apply"}:
        inputs = {"value": view("inputs", source_formal, activations),
                  "stats": view("inputs", "stats", stats),
                  "scale": view("inputs", "scale", scales)}
        if family == "norm_apply_q8":
            if (type(dual) is not bool or type(col_share) is not bool
                    or warps not in ((2, 4, 8) if col_share else (4, 8, 16))
                    or groups_per_warp not in ((1, 2) if col_share else (1, 2, 4))
                    or width % (warps * 32 * groups_per_warp)):
                raise CodegenError("Invalid SM120 norm apply Q8 geometry or dual output.")
            outputs = {"q8": view("outputs", "result_1" if dual else "result", q8)}
            if dual:
                outputs["bf16"] = view("outputs", "result_0", activations)
        else:
            inputs["bias"] = view("inputs", "bias", scales)
            outputs = {"bf16": view("outputs", "result", activations)}
        aliases = (("bf16", "value"),)
    elif family == "norm_stats":
        inputs = {"source": view("inputs", source_formal, activations)}
        outputs = {"stats": view("outputs", "result", stats)}
        aliases = ()
    else:
        inputs = {"source": view("inputs", source_formal, activations),
                  "addend": view("inputs", "addend", activations)}
        outputs = {"residual": view("outputs", "result_0", activations)}
        aliases = (("residual", "source"), ("residual", "addend"))
        if family == "add_rms_norm_q8":
            if warps not in (8, 16, 32) or width % (warps * 32) or type(params["keep_in_regs"]) is not bool:
                raise CodegenError("Invalid SM120 residual RMSNorm Q8 geometry.")
            inputs["scale"] = view("inputs", "scale", scales)
            outputs["q8"] = view("outputs", "result_1", q8)
        else:
            outputs["stats"] = view("outputs", "result_1", stats)
    if raw["variant"] == "sm120_fast" and (warps not in (4, 8, 16, 32) or params["vec"] not in (2, 4, 8)
            or params["tile"] != warps * 32 * params["vec"]
            or attrs["use_mean"] or attrs["axis"] not in (1, -1) or attrs.get("round_before_scale")):
        raise CodegenError("SM120 fast norms require full-row RMS semantics and a valid tile.")
    if ("q8" in outputs or family == "norm_apply") and (epsilon is None or not isfinite(epsilon) or epsilon <= 0):
        raise CodegenError("SM120 norm apply requires finite positive epsilon.")
    if "q8" in outputs:
        q8_abi = outputs["q8"][0]["abi"]
        if q8_abi["pool_byte_offset"] % 4 or q8_abi["alignment_bytes"] % 4:
            raise CodegenError("SM120 Q8 headers require 4-byte alignment.")
    return {
        **_checked_native_views(raw, {**inputs, **outputs}, writable=outputs, label="SM120 norm",
                                alignment=1, exact_aliases=aliases, state_aliases=False),
        "epsilon": epsilon, "dual_output": dual, "rows": rows,
        "groups_per_warp": groups_per_warp, "col_share": col_share, "num_stages": num_stages,
    }
