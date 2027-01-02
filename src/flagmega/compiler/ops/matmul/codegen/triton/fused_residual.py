# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering for an ordinary dense projection with a residual epilogue."""

from dataclasses import replace

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    _scalar_last_axis_domain,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _flattened_buffers
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _split_n_gemv_call
from flagmega.compiler.ops.matmul.codegen.triton.select import DenseMatmulCandidateProvider
from flagmega.errors import CodegenError
from flagmega.ir import DType, TupleType, logical_type

_FAMILY = "dense_matmul_residual"


@register_fused_region_provider("dense_projection_residual")
def propose_dense_residual_region(node, context, hint):
    implementations = context.implementations(_FAMILY, node=node)
    if not implementations:
        return None
    output_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
    output_logical = logical_type(output_type)
    width = output_logical.shape[-1].fixed_value
    reduction = logical_type(context.module.node_map[node.inputs[0]].type).shape[-1].fixed_value
    text_decoder = context.module.metadata.get("scope") == "text-decoder"
    if text_decoder and "stats_tile" not in hint and output_logical.dtype == DType.BFLOAT16:
        pipelined = next(
            (impl for impl in implementations if impl.parameters.get("pdl_weight_preload") == 3),
            None,
        )
        if pipelined is not None:
            p_tile = pipelined.parameters["tile_n"]
            p_bk = pipelined.parameters["block_k"]
            if reduction >= 4 * p_bk and reduction % p_bk == 0 and width % p_tile == 0 and 256 <= width < reduction:
                return propose_ragged(
                    node, context, _FAMILY, width, tile=p_tile, implementations=(pipelined,),
                )
    if text_decoder and "stats_tile" in hint and output_logical.dtype == DType.BFLOAT16:
        pipelined_o = next(
            (impl for impl in implementations if impl.parameters.get("pdl_weight_preload") == 4),
            None,
        )
        if pipelined_o is not None:
            p_tile = pipelined_o.parameters["tile_n"]
            p_bk = pipelined_o.parameters["block_k"]
            stats_tile = hint["stats_tile"]
            if (
                reduction == 4 * p_bk and width >= 1024 and width % p_tile == 0
                and p_tile % stats_tile == 0
            ):
                return propose_ragged(
                    node, context, _FAMILY, width, tile=p_tile, implementations=(pipelined_o,),
                )
    implementations = tuple(impl for impl in implementations if impl.parameters.get("pdl_weight_preload") not in (3, 4))
    if not implementations:
        return None
    projection = next(op for op in node.attrs["region"].nodes if op.op == "math.matmul")
    proposal = DenseMatmulCandidateProvider().propose(replace(projection, metadata=node.metadata), context)
    params = {"tile_n": 4, "block_k": 2048, "compute_num_warps": 8}
    if proposal is not None:
        candidate = next(item for item in proposal.candidates if item.id == proposal.default_candidate)
        if candidate.parameters["variant"] == "split_n_gemv":
            for key in (*params, "eviction_policy"):
                if key in candidate.parameters:
                    params[key] = candidate.parameters[key]
    if "stats_tile" in hint:
        stats_tile = hint["stats_tile"]
        params["tile_n"] = stats_tile
        implementation = implementations[0].parameters
        option = implementation.get("stats_tile_n")
        reduction = logical_type(context.module.node_map[node.inputs[0]].type).shape[-1].fixed_value
        # A complete projection tile keeps one contiguous 256-element K stripe per warp.
        if (
            option and width >= 1024 and width % option == 0 and option % stats_tile == 0
            and reduction == params["block_k"] == 256 * params["compute_num_warps"]
        ):
            params["tile_n"] = option
    return propose_ragged(
        node, context, _FAMILY, width, tile=params["tile_n"],
        implementations=implementations, semantic_parameters=params,
    )


@register_builtin_family_encoder(_FAMILY, category="matmul")
def dense_residual_call(raw):
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    attrs = raw["semantic_attrs"]
    with_stats = "stats_tile" in attrs
    if raw["variant"] != "split_n_gemv" or len(inputs) != 3 or len(outputs) != (2 if with_stats else 1):
        raise CodegenError("Dense residual requires a projection with one residual operand.")
    source, weight, residual = inputs
    result = outputs[0]
    tile = _split_n_gemv_call(raw, operands=(source, weight, None, result))
    abi = residual["abi"]
    access = _scalar_last_axis_domain(abi, "_fm_n", owner="Split-N GEMV residual")
    if (_static_shape(abi, "logical_shape") != (1, tile["n"]) or access["capacity"] != tile["n"]
            or abi["scalar_dtype"] != "bfloat16" or not tile["low_precision"]):
        raise CodegenError("Dense residual requires a complete scalar BF16 row.")
    if with_stats:
        stats = outputs[1]
        stats_abi = stats["abi"]
        stats_tile = attrs["stats_tile"]
        extent, remainder = divmod(tile["n"], stats_tile)
        if (remainder or tile["tile_n"] % stats_tile or stats_abi["scalar_dtype"] != "float32"
                or _static_shape(stats_abi, "logical_shape") != (1, extent)
                or _static_shape(stats_abi, "local_capacity_shape") != (1, extent)
                or stats_abi["scalar_storage_strides"][-1] != 1):
            raise CodegenError("Dense residual square sums require one complete FP32 output per projection tile.")
        tile.update(stats_out=_pointer(stats), stats_tile=stats_tile, stats_groups=tile["tile_n"] // stats_tile)
        weight_abi = weight["abi"]
        tile["vector_preload"] = (
            tile["stats_groups"] > 1 and tile["k"] == tile["block_k"]
            and tuple(weight_abi["scalar_storage_strides"]) == (tile["k"], 1)
            and tuple(weight_abi["logical_coordinate_expressions"]) == ("local_coord_0", "local_coord_1")
            and weight_abi.get("owner_count") == 1 and weight_abi.get("alignment_bytes", 1) >= 16
        )
        tile["warp_row_fold"] = (
            raw["parameters"].get("warp_row_fold", False) and tile["vector_preload"]
            and tile["k"] == 2048 and tile["tile_n"] == 8
            and raw["parameters"].get("compute_num_warps") == 8
        )
    prefetch_depth = int(raw["parameters"].get("pdl_weight_preload") or 0)
    weight_readonly = weight["actual"] in raw.get("readonly_inputs", ())
    contiguous_bf16 = all(
        tuple(buf["abi"]["local_capacity_shape"]) == shape
        and tuple(buf["abi"]["scalar_storage_strides"]) == (shape[-1], 1)
        and buf["abi"].get("scalar_dtype") == "bfloat16"
        and buf["abi"].get("owner_count") == 1
        and buf["abi"].get("coordinate_space") == "canonical_global"
        and tuple(buf["abi"].get("logical_coordinate_expressions", ())) == ("local_coord_0", "local_coord_1")
        and int(buf["abi"].get("alignment_bytes", 1)) >= 16
        for buf, shape in (
            (source, (1, tile["k"])), (weight, (tile["n"], tile["k"])),
            (residual, (1, tile["n"])), (result, (1, tile["n"])),
        )
    )
    pipelined_down = (
        not with_stats and prefetch_depth == 3 and weight_readonly and contiguous_bf16
        and tile["tile_n"] == 2 and tile["block_k"] == 1024
        and tile["k"] >= 4 * tile["block_k"] and tile["k"] % tile["block_k"] == 0
        and tile["n"] % tile["tile_n"] == 0 and raw["parameters"].get("compute_num_warps") == 4
    )
    pipelined_o = (
        with_stats and prefetch_depth == 4 and weight_readonly and contiguous_bf16
        and tile["tile_n"] == 8 and tile["block_k"] == 512
        and tile["k"] == 4 * tile["block_k"] and tile["n"] % tile["tile_n"] == 0
        and raw["parameters"].get("compute_num_warps") == 4
    )
    prefetch = (prefetch_depth == 1 and weight_readonly) or pipelined_down or pipelined_o
    # Keep the selected dense reduction tile and give the successor time to preload long rows.
    tile["release_mid_reduction"] = (
        not pipelined_down and not pipelined_o and prefetch and tile["tile_n"] == 4 and tile["block_k"] == 2048
        and tile["k"] >= 4 * tile["block_k"] and tile["k"] % tile["block_k"] == 0
        and 256 <= tile["n"] < tile["k"] and tile["n"] % tile["tile_n"] == 0
        and raw["parameters"].get("compute_num_warps") == 8 and tile["eviction_policy"] == "evict_first"
    )
    return {
        **tile, "residual": _pointer(residual), "residual_offset": access["offset"],
        "handles_pdl": prefetch,
        "readonly_pdl_prefetch": prefetch,
        "pipelined_down_residual": pipelined_down,
        "pipelined_o_residual": pipelined_o,
        "residual_active": access["active"], "residual_first": raw["semantic_attrs"]["residual_first"],
    }
