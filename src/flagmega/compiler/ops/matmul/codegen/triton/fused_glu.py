# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering for an ordinary dense gate and up projection region."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _next_power_of_two,
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _flattened_buffers
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _split_n_gemv_call
from flagmega.errors import CodegenError
from flagmega.ir import logical_type


@register_fused_region_provider("paired_dense_glu", "rms_paired_dense_glu")
def propose_dense_glu_region(node, context, hint):
    family = "dense_matmul_glu"
    implementations = tuple(
        impl for impl in context.implementations(family, node=node)
        if hint["fusion_kind"] in impl.contract.get("fusion_kinds", ())
    )
    if not implementations:
        return None
    width = logical_type(node.type).shape[-1].fixed_value
    reduction = logical_type(context.module.node_map[node.inputs[0]].type).shape[-1].fixed_value
    topology = getattr(getattr(context.target, "machine", None), "topology", None)
    tile = 8
    if (topology is not None and hint.get("with_stats") and reduction == 2048
            and width > 8192 and width % 16 == 0 and width // 16 >= 3 * topology.sm_count):
        # The paired projections reuse one prepared activation across two groups
        # while leaving at least three output tiles per SM.
        tile = 16
    implementation = next(
        (impl for impl in implementations if impl.parameters["tile_n"] == tile), implementations[0],
    )
    return propose_ragged(
        node, context, family, width, tile=implementation.parameters["tile_n"],
        implementations=(implementation,),
    )


@register_builtin_family_encoder("dense_matmul_glu", category="matmul")
def dense_glu_call(raw):
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    attrs = raw["semantic_attrs"]
    rms = attrs.get("fusion_kind") == "rms_paired_dense_glu"
    with_stats = bool(attrs.get("with_stats"))
    if raw["variant"] != "split_n_gemv" or len(inputs) != 3 + int(rms) + int(with_stats) or len(outputs) != 1:
        raise CodegenError("Dense GLU requires two projections sharing a single activation.")
    tile = _split_n_gemv_call(raw, operands=(*inputs[:3], *outputs))
    if not rms:
        return tile
    source_abi, scale_abi = inputs[0]["abi"], inputs[3]["abi"]
    if (_static_shape(scale_abi, "logical_shape") != (tile["k"],)
            or _static_shape(scale_abi, "local_capacity_shape") != (tile["k"],)
            or scale_abi["scalar_dtype"] != "bfloat16" or scale_abi["scalar_storage_strides"][-1] != 1
            or source_abi["scalar_dtype"] != "bfloat16" or source_abi["scalar_storage_strides"][-1] != 1):
        raise CodegenError("Dense RMS GLU requires a contiguous BF16 activation and normalization scale.")
    if with_stats:
        stats = inputs[4]
        stats_abi = stats["abi"]
        rows, extent = _static_shape(stats_abi, "logical_shape")
        if (rows != 1 or not 0 < extent <= tile["k"] or stats_abi["scalar_dtype"] != "float32"
                or _static_shape(stats_abi, "local_capacity_shape") != (1, extent)
                or stats_abi["scalar_storage_strides"][-1] != 1):
            raise CodegenError("Dense RMS GLU requires complete scalar FP32 square-sum partials.")
        tile.update(norm_stats=_pointer(stats), norm_stats_extent=extent, norm_stats_tile=_next_power_of_two(extent))
    return {**tile, "norm_weight": _pointer(inputs[3]), "norm_tile": _next_power_of_two(tile["k"]),
            "epsilon": attrs["epsilon"], "weight_bias": attrs["weight_bias"]}
