# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense."""

from __future__ import annotations

from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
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
from flagmega.compiler.ops.matmul.codegen.triton.bindings.dense_descriptors import (
    _dense_weight_descriptors as _dense_weight_descriptors,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.dense_descriptors import (
    _validate_dense_weight_layout as _validate_dense_weight_layout,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.dense_schedule import (
    _configure_dense_shared_pipeline as _configure_dense_shared_pipeline,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.dense_schedule import (
    _configure_dense_variant as _configure_dense_variant,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import (
    _configure_dense_lhs_staging as _configure_dense_lhs_staging,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import (
    _dense_matmul_mma_call as _dense_matmul_mma_call,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _split_n_gemv_call as _split_n_gemv_call
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _split_wmma_call as _split_wmma_call
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _warp_gemv_call as _warp_gemv_call
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _COREX_BF16_DOT_SHAPES as _COREX_BF16_DOT_SHAPES,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _COREX_PACKED_PROJECTION_SHAPES as _COREX_PACKED_PROJECTION_SHAPES,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _COREX_PREFILL_GEMV_BM as _COREX_PREFILL_GEMV_BM,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _COREX_PREFILL_GEMV_SHAPES as _COREX_PREFILL_GEMV_SHAPES,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC as _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _COREX_ROUTER_TILES as _COREX_ROUTER_TILES,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _configure_corex_router_launch as _configure_corex_router_launch,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    _corex_prefill_gemv_bm as _corex_prefill_gemv_bm,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.platforms.iluvatar.bi_v150.dense import (
    corex_router_recipe as corex_router_recipe,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.weight_access import (
    _dense_weight_access as _dense_weight_access,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.weight_access import (
    _k_major_n8_k16_k_contiguity as _k_major_n8_k16_k_contiguity,
)
from flagmega.compiler.ops.matmul.codegen.triton.bindings.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.errors import CodegenError


def _tiled_gemm_call(raw) -> dict[str, object]:
    from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent

    params = raw["parameters"]
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    _, width = _static_shape(result["abi"], "local_capacity_shape")
    bm = params["mma_tile_m"]
    bn = params["mma_tile_n"]
    bk = params["mma_tile_k"]
    num_stages = params.get("mma_num_stages", 2)
    source_dtype = str(source["abi"]["scalar_dtype"])
    return {
        "width": width,
        "k": k,
        "tile_m": bm,
        "tile_n": bn,
        "tile_k": bk,
        "tiles_n": -(-width // bn),
        "num_stages": num_stages,
        "tokens": emit_active_extent(result["abi"], 0),
        "transpose_b": bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
        "use_ieee_fp32": source_dtype == "float32",
        "compute_dtype": _triton_dtype(source_dtype),
        "output_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
        "source_ptr": _pointer(source),
        "source_row_stride": source["abi"]["scalar_storage_strides"][0],
        "source_col_stride": source["abi"]["scalar_storage_strides"][1],
        "weight_ptr": _pointer(weight),
        "weight_row_stride": weight["abi"]["scalar_storage_strides"][0],
        "weight_col_stride": weight["abi"]["scalar_storage_strides"][1],
        "output_ptr": _pointer(result),
        "output_row_stride": result["abi"]["scalar_storage_strides"][0],
        "output_col_stride": result["abi"]["scalar_storage_strides"][1],
    }


def _dense_matmul_core(raw) -> dict[str, object]:
    if raw["variant"] == "tiled_gemm":
        return _tiled_gemm_call(raw)
    if raw["variant"] == "warp_gemv":
        return _warp_gemv_call(raw)
    if raw["variant"] == "split_wmma":
        return _split_wmma_call(raw)
    from flagmega.compiler.core.codegen.triton.layout.fusion import producer_post_program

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
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result")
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
    scalar_access = None
    if raw["parameters"].get("scalar_access_mode") == "scalar" and variant == "gemv":
        scalar_source = _scalar_last_axis_domain(
            source_abi, "dense_local_k_scalar", owner="DenseMatMul lhs", row_coordinate=row_coordinate,
        )
        scalar_result = _scalar_last_axis_domain(
            result_abi, "dense_local_n_scalar", owner="DenseMatMul result", row_coordinate=row_coordinate,
        )
        _, scalar_weight_offset = _dense_weight_access(
            weight,
            packed_layout=None if packed_layout is None else str(packed_layout),
            transpose_b=bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
            local_n="dense_local_n_scalar",
            local_k="dense_local_k_scalar",
            global_n="dense_global_n_scalar",
            global_k="dense_global_k_scalar",
        )
        scalar_access = {
            "source_offset_scalar": scalar_source["offset"],
            "weight_offset_scalar": scalar_weight_offset,
            "result_offset_scalar": scalar_result["offset"],
            "global_n_scalar": scalar_result["global_scalar"],
            "global_k_scalar": scalar_source["global_scalar"],
        }
    helper_by_variant = {
        "gemv": "_flagmega_dense_matmul_gemv_accumulate",
        "wide_gemv": "_flagmega_dense_matmul_wide_gemv_accumulate",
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
        **(scalar_access or {}),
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
        "reduction_pipeline_stages": raw["parameters"].get("reduction_pipeline_stages"),
        "reduction_values_per_lane": raw["parameters"].get("reduction_values_per_lane"),
        "reduction_lanes_per_warp": raw["parameters"].get("reduction_lanes_per_warp"),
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
        raw.get("dynamic_active_prefix") and variant == "packed_k_major_gemv"
        and not (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and tile_n == 64 and "task_mapping" in raw["parameters"])
        and len(source_rows) == 1 and local_m >= 32 and result.get("active_m") == "dim_tokens"
        and (global_k, global_n) in _COREX_BF16_DOT_SHAPES
        and source_domain["capacity"] == global_k and result_domain["capacity"] >= 64
        and all(abi["scalar_dtype"] == "bfloat16" for abi in (source_abi, weight_abi, result_abi))
        and not (result.get("fusion_post_lines") or descriptor_requests)
    ):
        result["prefill_body_template"] = "kernels/matmul/dense_matmul/platforms/iluvatar/bi_v150/prefill_body.py.jinja"
    if variant == "gemv" and "task_mapping" in raw["parameters"]:
        _configure_corex_router_launch(raw, result, source_abi, weight_abi, result_abi)
    return result
