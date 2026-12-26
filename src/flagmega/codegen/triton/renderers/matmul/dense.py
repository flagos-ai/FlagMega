# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset, emit_storage_pointer
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _buffer_from_formals,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _partial_group_owner_expression_for_axes
from flagmega.codegen.triton.renderers.matmul.dense_descriptors import (
    _dense_weight_descriptors as _dense_weight_descriptors,
)
from flagmega.codegen.triton.renderers.matmul.dense_descriptors import (
    _validate_dense_weight_layout as _validate_dense_weight_layout,
)
from flagmega.codegen.triton.renderers.matmul.dense_schedule import (
    _configure_dense_shared_pipeline as _configure_dense_shared_pipeline,
)
from flagmega.codegen.triton.renderers.matmul.dense_schedule import _configure_dense_variant as _configure_dense_variant
from flagmega.codegen.triton.renderers.matmul.gemv import _configure_dense_lhs_staging as _configure_dense_lhs_staging
from flagmega.codegen.triton.renderers.matmul.gemv import _dense_matmul_mma_call as _dense_matmul_mma_call
from flagmega.codegen.triton.renderers.matmul.gemv import _split_n_gemv_call as _split_n_gemv_call
from flagmega.codegen.triton.renderers.matmul.gemv import _split_wmma_call as _split_wmma_call
from flagmega.codegen.triton.renderers.matmul.gemv import _warp_gemv_call as _warp_gemv_call
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _COREX_BF16_DOT_SHAPES as _COREX_BF16_DOT_SHAPES,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _COREX_PACKED_PROJECTION_SHAPES as _COREX_PACKED_PROJECTION_SHAPES,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _COREX_PREFILL_GEMV_BM as _COREX_PREFILL_GEMV_BM,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _COREX_PREFILL_GEMV_SHAPES as _COREX_PREFILL_GEMV_SHAPES,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC as _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _COREX_ROUTER_TILES as _COREX_ROUTER_TILES,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _configure_corex_packed_launch as _configure_corex_packed_launch,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _configure_corex_router_launch as _configure_corex_router_launch,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    _corex_prefill_gemv_bm as _corex_prefill_gemv_bm,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    corex_packed_projection_tiles as corex_packed_projection_tiles,
)
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150.dense import (
    corex_router_recipe as corex_router_recipe,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import _dense_weight_access as _dense_weight_access
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.errors import CodegenError


def _dense_matmul_core(raw) -> dict[str, object]:
    if raw["variant"] == "warp_gemv":
        return _warp_gemv_call(raw)
    if raw["variant"] == "split_wmma":
        return _split_wmma_call(raw)
    from flagmega.codegen.triton.layout.fusion import producer_post_program

    # A split carry is a different mathematical order, never an implementation
    # choice for relaxed or complete-K MMA semantics (including direct TIR).
    split_order = "split_k4_k32_mma_k16_pairtree"
    split_mode = raw.get("parameters", {}).get("accumulation_mode") == "split_k4_mma"
    if (
        split_mode
        or raw.get("semantic_attrs", {}).get("reduction_order") == split_order
        or raw.get("facts", {}).get("split_k4_ordered_mma_accumulation") is True
    ) and (
        not split_mode
        or raw.get("semantic_attrs", {}).get("reduction_order") != split_order
        or raw.get("variant") != "packed_tensor_descriptor_smem_pipeline_gemv"
        or raw.get("semantic_op") != "ftt.packed_matmul"
        or raw.get("facts", {}).get("split_k4_ordered_mma_accumulation") is not True
        or raw.get("facts", {}).get("ordered_mma_accumulation", False)
    ):
        raise CodegenError("Split-K4 descriptor MMA requires its exact semantic order, variant, and unique fact.")
    variant = str(raw["variant"])
    if variant == "split_n_gemv":
        return _split_n_gemv_call(raw)
    if "mma_rhs_load" in raw.get("parameters", {}) and variant != "packed_tensor_descriptor_smem_pipeline_gemv":
        raise CodegenError("Direct MMA RHS load requires the packed descriptor pipeline.")
    if (
        raw.get("semantic_attrs", {}).get("post_ops")
        and raw["semantic_attrs"].get("output_data_type") == "bfloat16"
        and variant not in {"packed_k_major_gemv", "packed_tensor_descriptor_smem_pipeline_gemv"}
    ):
        raise CodegenError(f"DenseMatMul variant {variant!r} has no BF16 projection widening epilogue.")
    if str(raw["variant"]) == "mma":
        return _dense_matmul_mma_call(raw)
    greedy_epilogue = raw["parameters"].get("epilogue") == "cast_logits_argmax"
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result_0" if greedy_epilogue else "result")
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    source_rows = _static_shape(source_abi, "local_capacity_shape")[:-1]
    if source_rows != _static_shape(result_abi, "local_capacity_shape")[:-1]:
        raise CodegenError("DenseMatMul lhs/result owner-local row domains must match.")
    local_m = prod(source_rows, start=1)
    row_coordinate = "dense_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets", owner="DenseMatMul lhs", row_coordinate=row_coordinate
    )
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets", owner="DenseMatMul result", row_coordinate=row_coordinate
    )
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    packed_layout = raw["parameters"].get("packed_layout")
    _validate_dense_weight_layout(raw, packed_layout, weight_abi, global_k, global_n)

    weight_pointer, weight_offset = _dense_weight_access(
        weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
        local_n="dense_local_n_offsets[:, None]",
        local_k="dense_local_k_offsets[None, :]",
        global_n="dense_global_n[:, None]",
        global_k="dense_global_k[None, :]",
    )
    helper_by_variant = {
        "gemv": "_flagmega_dense_matmul_gemv_accumulate",
        "tensor_descriptor_gemv": ("_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"),
        "tensor_descriptor_smem_pipeline_gemv": ("_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"),
        "tensor_descriptor_smem_pipeline_aux_gemv": ("_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"),
        "packed_k_major_gemv": ("_flagmega_dense_matmul_packed_k_major_gemv_accumulate"),
        "packed_k_major_mma": None,
        "packed_k_major_mma_accumulator": None,
        "packed_k_major_mma_prefetch": None,
        "packed_k_major_threaded_fma": None,
        "packed_tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_packed_tensor_descriptor_smem_pipeline_accumulate"
        ),
        "split_k_gemv": "_flagmega_dense_matmul_split_k_gemv_accumulate",
        "split_k_packed_k_major_gemv": ("_flagmega_dense_matmul_split_k_packed_k_major_gemv_accumulate"),
        "split_k_n_packed_k_major_gemv": ("_flagmega_dense_matmul_split_k_n_packed_k_major_gemv_accumulate"),
    }
    reduction_tile = raw["parameters"]["split_k_block_k" if variant.startswith("split_k") else "block_k"]
    try:
        accumulate_helper = helper_by_variant[variant]
    except KeyError as error:
        raise CodegenError(f"TIR DenseMatMul variant {variant!r} has no local-shard template ABI.") from error
    block_k = _bounded_vector_tile(
        reduction_tile,
        source_domain["capacity"],
        name="DenseMatMul reduction tile",
    )
    tile_n = _bounded_vector_tile(
        raw["parameters"]["tile_n"],
        result_domain["capacity"],
        name="DenseMatMul output tile",
    )
    if variant in {"packed_k_major_mma", "packed_k_major_mma_prefetch", "packed_k_major_mma_accumulator"}:
        expected_output = {"float32", "bfloat16"} if variant == "packed_k_major_mma_accumulator" else {"bfloat16"}
        if (
            source_abi["scalar_dtype"] != "bfloat16"
            or weight_abi["scalar_dtype"] != "bfloat16"
            or result_abi["scalar_dtype"] not in expected_output
        ):
            raise CodegenError(f"Packed BF16 MMA requires BF16 operands and {expected_output} result.")
        if source_domain["capacity"] != global_k:
            raise CodegenError("Packed BF16 MMA requires the complete logical reduction on each owner.")
        # Tensor Core dimensions stay legal even for smaller owner tails.
        block_k = max(32, block_k)
        tile_n = max(16, tile_n)
    descriptor_requests, weight_pointer, descriptor_geometry = _dense_weight_descriptors(
        raw, variant, weight, weight_abi, weight_pointer, block_k, tile_n, global_k, global_n, packed_layout
    )

    result = {
        **producer_post_program(
            raw, "dense_accumulator" if variant == "packed_tensor_descriptor_smem_pipeline_gemv" else "dense_result"
        ),
        "source": _pointer(source),
        "weight": weight_pointer,
        "result": _pointer(result),
        "local_k_capacity": source_domain["capacity"],
        "local_n_capacity": result_domain["capacity"],
        "local_m_capacity": local_m,
        **({"active_m": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "source_active": source_domain["active"],
        "source_owner_active": source_domain["owner_active"],
        "source_active_extent": source_domain["physical_active_extent"],
        "source_lane_count": source_domain["lane_count"],
        "source_owner_offset": source_domain["owner_base_offset"],
        "source_local_offset": source_domain["local_offset"],
        "result_active": result_domain["active"],
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "global_k": source_domain["global_scalar"],
        "global_n": result_domain["global_scalar"],
        "global_k_size": global_k,
        "global_n_size": global_n,
        "weight_offset": weight_offset,
        "weight_k_contiguity": (
            _k_major_n8_k16_k_contiguity(
                weight_abi,
                source_abi,
                local_k_capacity=source_domain["capacity"],
                block_k=block_k,
            )
            if packed_layout == "k_major_n8_k16"
            else 1
        ),
        "packed_layout": None if packed_layout is None else str(packed_layout),
        # weight_offset counts scalar elements, also for typed-vector storage.
        "weight_itemsize": (int(weight_abi["scalar_itemsize"]) if "scalar_itemsize" in weight_abi else None),
        "accumulate_helper": accumulate_helper,
        "block_k": block_k,
        "tile_n": tile_n,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        "host_tensor_descriptor_requests": descriptor_requests,
    }
    _configure_dense_variant(
        raw,
        variant,
        result,
        descriptor_requests,
        weight_abi,
        block_k,
        tile_n,
        global_k,
        local_m,
        source_abi,
        result_abi,
        source_domain,
        row_coordinate,
        descriptor_geometry,
        packed_layout,
    )

    _configure_dense_lhs_staging(raw, result)
    # Only the dynamic CoreX prompt path can use the 2-D tile. Decode uses
    # its existing GEMV, with the exact same packed weight allocation.
    if (
        raw.get("corex_dynamic") and variant == "packed_k_major_gemv"
        and not (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and tile_n == 64 and "task_mapping" in raw["parameters"])
        and len(source_rows) == 1 and local_m >= 32 and result.get("active_m") == "dim_tokens"
        and (global_k, global_n) in _COREX_BF16_DOT_SHAPES
        and source_domain["capacity"] == global_k and result_domain["capacity"] >= 64
        and all(abi["scalar_dtype"] == "bfloat16" for abi in (source_abi, weight_abi, result_abi))
        and not (greedy_epilogue or result.get("fusion_post_lines") or descriptor_requests)
    ):
        result["corex_prefill_bf16"] = True
    if (raw.get("platform") == "iluvatar" and variant == "packed_k_major_gemv"
            and "task_mapping" in raw["parameters"]):
        _configure_corex_packed_launch(raw, result, source_abi, weight_abi, result_abi)
    if variant == "gemv" and "task_mapping" in raw["parameters"]:
        _configure_corex_router_launch(raw, result, source_abi, weight_abi, result_abi)
    if greedy_epilogue:
        _configure_projection_argmax(raw, result, source_abi, result_abi)
    return result


def _configure_projection_argmax(raw, call, source_abi, logits_abi):
    if (
        raw["variant"] != "packed_tensor_descriptor_smem_pipeline_gemv"
        or call.get("lhs_stage_extent") != call["local_k_capacity"]
        or call["local_m_capacity"] != 1
        or logits_abi["scalar_dtype"] != "float32"
    ):
        raise CodegenError("Packed projection argmax requires FP32 logits and one fully staged BF16 row.")
    attrs = raw["semantic_attrs"]
    token = _buffer(raw, "outputs", "result_1")
    partial_max = _buffer(raw, "workspaces", "partial_max")
    partial_index = _buffer(raw, "workspaces", "partial_index")
    scratch_shape = _static_shape(partial_max["abi"], "logical_shape")
    owners = scratch_shape[-1]
    if (
        scratch_shape != (1, owners)
        or _static_shape(partial_index["abi"], "logical_shape") != scratch_shape
        or owners != logits_abi["placement_owner_count"]
        or token["abi"]["scalar_dtype"] != "int32"
        or _static_shape(token["abi"], "logical_shape") != (1,)
    ):
        raise CodegenError("Packed projection argmax requires one maximum and index per mesh owner.")
    call["greedy_epilogue"] = {
        "round_logits": attrs["round_logits"],
        "owners": owners,
        "partial_max": _pointer(partial_max),
        "partial_index": _pointer(partial_index),
        "token": _pointer(token),
        "token_offset": emit_local_scalar_offset(token["abi"], ("0",)),
    }

    norm = attrs["norm"]
    if not norm:
        return
    extent = call["lhs_stage_extent"]
    domain = _scalar_last_axis_domain(source_abi, "norm_k", owner="Packed projection RMS input")
    stage = {**norm, "source_offset": domain["offset"], "extent": extent}
    for role in ("scale", "bias") if norm.get("has_bias") else ("scale",):
        binding = _buffer(raw, "inputs", role)
        affine = _scalar_last_axis_domain(binding["abi"], "norm_k", owner=f"Packed projection RMS {role}")
        if affine["capacity"] != extent:
            raise CodegenError(f"Packed projection RMS {role} must cover the staged row.")
        stage[role] = _pointer(binding)
        stage[f"{role}_offset"] = affine["offset"]
    if norm["kind"] == "partial":
        partial = _buffer(raw, "inputs", "partial_stats")
        abi = partial["abi"]
        if (
            abi["scalar_dtype"] != "float32"
            or abi["storage_kind"] != "compact_per_owner"
            or abi["placement_owner_count"] != owners
            or _static_shape(abi, "local_capacity_shape") != (1, 1, 1)
        ):
            raise CodegenError("Packed projection RMS requires one compact FP32 statistic per mesh owner.")
        axes = tuple(abi["distributed_type"]["partial"]["axes"])
        stage.update(
            partial_stats=emit_storage_pointer(abi, str(partial["runtime_argument"])),
            partial_owner=_partial_group_owner_expression_for_axes(abi, axes, "norm_owner"),
            partial_offset=emit_local_scalar_offset(abi, ("0", "0", "0")),
            partial_stride=abi["component_stride_scalar_elements"],
            owners=owners,
        )
    call["projection_norm_stage"] = stage
