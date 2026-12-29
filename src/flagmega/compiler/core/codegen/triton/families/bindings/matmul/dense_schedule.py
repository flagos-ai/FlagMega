# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton dense schedule."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import _scalar_last_axis_domain
from flagmega.errors import CodegenError


def _configure_dense_variant(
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
):
    if variant == "packed_k_major_mma_accumulator":
        splits = raw["parameters"].get("accumulation_splits", 1)
        if (
            type(splits) is not int
            or splits <= 0
            or splits & (splits - 1)
            or (splits > 1 and global_k % (splits * block_k))
        ):
            raise CodegenError("MMA accumulator splits require a positive power of two and complete K tiles.")
        load_layout = raw["parameters"].get("weight_load_layout", "mma")
        if load_layout not in ("mma", "coalesced"):
            raise CodegenError("MMA accumulator weight_load_layout must be 'mma' or 'coalesced'.")
        result.update(
            accumulation_splits=splits, partition_k=global_k // splits, coalesced_weight_load=load_layout == "coalesced"
        )
    if variant == "packed_k_major_mma_prefetch":
        from flagmega.compiler.core.codegen.triton.families.bindings.matmul.dense_matmul import mma_prefetch_context

        result.update(mma_prefetch_context(raw["parameters"], result))
    if variant == "packed_k_major_threaded_fma":
        dot_lanes = int(raw["parameters"]["dot_lanes"])
        values_per_lane = int(raw["parameters"]["values_per_lane"])
        if (
            source_abi["scalar_dtype"] != "bfloat16"
            or weight_abi["scalar_dtype"] != "bfloat16"
            or result_abi["scalar_dtype"] != "float32"
            or source_domain["capacity"] != global_k
            or dot_lanes < 32
            or dot_lanes & (dot_lanes - 1)
            or values_per_lane <= 0
            or block_k != dot_lanes * values_per_lane
            or global_k % block_k
        ):
            raise CodegenError("Threaded FMA requires BF16 operands, FP32 output and complete reduction chunks.")
        result.update(dot_lanes=dot_lanes, dot_warps=dot_lanes // 32, values_per_lane=values_per_lane)
        load_layout = raw["parameters"].get("weight_load_layout", "scalar")
        if load_layout not in ("scalar", "register8"):
            raise CodegenError("Threaded FMA weight_load_layout must be scalar or register8.")
        if load_layout == "register8" and (dot_lanes != 128 or values_per_lane != 8):
            raise CodegenError("Register8 FMA requires 128 lanes with eight ordered values per lane.")
        result["threaded_register8"] = load_layout == "register8"
        subtile = raw["parameters"].get("scalar_store_subtile_n", tile_n)
        if type(subtile) is not int or subtile <= 0 or subtile > tile_n or tile_n % subtile:
            raise CodegenError("Threaded FMA scalar store subtile must divide the logical vector tile.")
        if subtile != tile_n and load_layout != "register8":
            raise CodegenError("Threaded FMA subvector cooperation requires register8 loads.")
        result.update(threaded_work_n=subtile, threaded_subtasks=tile_n // subtile)

    if descriptor_requests:
        descriptor_kind, packed_descriptor, descriptor_block_shape = descriptor_geometry
        descriptor_n_offset = _scalar_last_axis_domain(
            result_abi,
            "dense_local_n_start",
            owner="DenseMatMul descriptor result",
            row_coordinate=row_coordinate,
        )["global_scalar"]
        descriptor_k_offset = _scalar_last_axis_domain(
            source_abi,
            "dense_local_k_start",
            owner="DenseMatMul descriptor lhs",
            row_coordinate=row_coordinate,
        )["global_scalar"]
        result.update(
            {
                "weight_descriptor": "weight_descriptor",
                "descriptor_kind": descriptor_kind,
                "descriptor_n_offset": (
                    "tl.full((), (dense_local_n_start), tl.int32)"
                    if descriptor_kind == "table"
                    else f"tl.full((), ({descriptor_n_offset}), tl.int32)"
                ),
                "descriptor_k_offset": (
                    "tl.full((), (dense_local_k_start), tl.int32)"
                    if descriptor_kind == "table"
                    else f"tl.full((), ({descriptor_k_offset}), tl.int32)"
                ),
                "transpose_b": bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
            }
        )
        if packed_descriptor:
            packed_k_offset = "dense_local_k_start" if descriptor_kind == "table" else descriptor_k_offset
            packed_n_offset = "dense_local_n_start" if descriptor_kind == "table" else descriptor_n_offset
            result.update(
                {
                    "descriptor_offsets": (
                        f"tl.full((), (({packed_k_offset}) // 16), tl.int32)",
                        f"tl.full((), (({packed_n_offset}) // 8), tl.int32)",
                        "tl.full((), 0, tl.int32)",
                        "tl.full((), 0, tl.int32)",
                    ),
                    "descriptor_block_shape": descriptor_block_shape,
                }
            )
    _configure_dense_shared_pipeline(raw, variant, result, source_abi, weight_abi, block_k, tile_n, packed_layout)


def _configure_dense_shared_pipeline(raw, variant, result, source_abi, weight_abi, block_k, tile_n, packed_layout):
    if variant in {
        "tensor_descriptor_smem_pipeline_gemv",
        "tensor_descriptor_smem_pipeline_aux_gemv",
        "packed_tensor_descriptor_smem_pipeline_gemv",
    }:
        pipeline = raw.get("transfer_pipeline")
        workspaces = raw.get("shared_workspaces")
        if not isinstance(pipeline, Mapping) or not isinstance(workspaces, (tuple, list)):
            raise CodegenError(
                "Shared-pipeline DenseMatMul requires typed transfer-pipeline and Shared workspace ABI metadata."
            )
        result["pipeline_contract"] = dict(pipeline)
        result["shared_workspaces"] = tuple(workspaces)
        result["num_stages"] = int(raw["parameters"]["num_stages"])
        result["producer_warps"] = int(raw["parameters"]["producer_warps"])
        result["producer_registers"] = int(raw["parameters"]["producer_registers"])
        if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
            parameters = raw["parameters"]
            accumulation_mode = parameters.get("accumulation_mode", "simt")
            if accumulation_mode not in {"simt", "ordered_mma", "split_k4_mma"}:
                raise CodegenError("Packed descriptor accumulation must be simt, ordered_mma, or split_k4_mma.")
            mma_block_k = parameters.get("mma_block_k", 128)
            if accumulation_mode == "split_k4_mma" and (
                type(mma_block_k) is not int
                or mma_block_k != 128
                or type(parameters.get("accumulation_splits", 1)) is not int
                or parameters.get("accumulation_splits", 1) != 1
                or block_k != 1024
                or tile_n != 16
                or parameters.get("block_k") != 1024
                or parameters.get("tile_n") != 16
                or result["local_k_capacity"] != 6144
                or int(parameters["consumer_warps"]) != 8
                or int(parameters["worker_width"]) != 32
                or pipeline.get("capacity") != 4
                or parameters.get("lhs_stage_extent") != 8192
                or parameters.get("lhs_copy_tile") != 1024
                or parameters.get("lhs_copy_kind") != "async"
                or "mma_rhs_load" in parameters
                or source_abi["scalar_dtype"] != "bfloat16"
                or weight_abi["scalar_dtype"] != "bfloat16"
                or int(source_abi.get("scalar_lane_count", 1)) != 1
                or packed_layout != "k_major_n8_k16"
            ):
                raise CodegenError(
                    "Split-K4 descriptor MMA requires the fixed BF16 K6144/K128/N16, eight-warp, four-slot staged-LHS "
                    "contract."
                )
            if accumulation_mode == "ordered_mma" and (
                type(mma_block_k) is not int
                or mma_block_k < 16
                or mma_block_k % 16
                or block_k % mma_block_k
                or tile_n % 8
                or source_abi["scalar_dtype"] != "bfloat16"
            ):
                raise CodegenError("Ordered descriptor MMA requires complete BF16 K16/N8 tiles.")
            result.update(accumulation_mode=accumulation_mode, mma_block_k=mma_block_k)
            if "mma_rhs_load" in parameters:
                if (
                    parameters["mma_rhs_load"] != "direct_dot"
                    or accumulation_mode != "ordered_mma"
                    or source_abi["scalar_dtype"] != "bfloat16"
                    or weight_abi["scalar_dtype"] != "bfloat16"
                    or packed_layout != "k_major_n8_k16"
                ):
                    raise CodegenError("MMA RHS load must be direct_dot with ordered BF16 packed descriptor tiles.")
                result["mma_rhs_load"] = "direct_dot"
            reduction_group = int(parameters["reduction_group"])
            consumer_warps = int(parameters["consumer_warps"])
            worker_width = int(parameters["worker_width"])
            if (
                reduction_group <= 0
                or reduction_group & (reduction_group - 1)
                or block_k % reduction_group
                or consumer_warps <= 0
                or tile_n % consumer_warps
            ):
                raise CodegenError("Packed descriptor DenseMatMul has an invalid reduction/consumer partition.")
            threads_per_warp_n = tile_n // consumer_warps
            if threads_per_warp_n <= 0 or worker_width % threads_per_warp_n:
                raise CodegenError("Packed descriptor DenseMatMul cannot partition a warp across its output tile.")
            threads_per_warp_k = worker_width // threads_per_warp_n
            if reduction_group % threads_per_warp_k:
                raise CodegenError(
                    "Packed descriptor DenseMatMul reduction group cannot be partitioned exactly across a warp."
                )
            reduction_groups = block_k // reduction_group
            reduction_unroll = parameters.get("reduction_unroll", reduction_groups)
            if (
                not isinstance(reduction_unroll, int)
                or isinstance(reduction_unroll, bool)
                or reduction_unroll <= 0
                or reduction_groups % reduction_unroll
            ):
                raise CodegenError("Packed descriptor DenseMatMul reduction unroll must divide its stage group count.")
            result.update(
                {
                    "reduction_group": reduction_group,
                    "reduction_groups_per_stage": reduction_groups,
                    "reduction_unroll": reduction_unroll,
                    "consumer_size_per_thread": (
                        1,
                        reduction_group // threads_per_warp_k,
                    ),
                    "consumer_threads_per_warp": (
                        threads_per_warp_n,
                        threads_per_warp_k,
                    ),
                    "consumer_warps_per_cta": (consumer_warps, 1),
                    "consumer_warps": consumer_warps,
                    "worker_width": worker_width,
                }
            )
