# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton dense descriptors."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.bindings.common import _static_shape
from flagmega.compiler.core.codegen.triton.families.bindings.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.compiler.core.codegen.triton.families.layout.tensor_map import packed_distributed_tensor_map_table_request
from flagmega.errors import CodegenError


def _dense_weight_descriptors(
    raw, variant, weight, weight_abi, weight_pointer, block_k, tile_n, global_k, global_n, packed_layout
):
    descriptor_requests = ()
    geometry = None
    descriptor_variants = {
        "tensor_descriptor_gemv",
        "tensor_descriptor_smem_pipeline_gemv",
        "tensor_descriptor_smem_pipeline_aux_gemv",
        "packed_tensor_descriptor_smem_pipeline_gemv",
    }
    if variant in descriptor_variants:
        descriptor_kind = str(raw["parameters"].get("descriptor_kind", "single"))
        # A descriptor table names one resident owner component per entry, so it
        # describes the local shape of whatever storage the weight has. A single
        # map spans the canonical tensor and therefore needs canonical storage.
        chip_local_table = descriptor_kind == "table" and str(weight_abi.get("storage_kind")) in {
            "compact_per_chip",
            "compact_per_owner",
        }
        if not chip_local_table and str(weight_abi.get("coordinate_space")) != "canonical_global":
            raise CodegenError("Tensor-descriptor DenseMatMul requires canonical-global RHS storage.")
        weight_shape = _static_shape(
            weight_abi,
            "local_capacity_shape" if chip_local_table else "logical_shape",
        )
        weight_strides = _static_shape(weight_abi, "scalar_storage_strides")
        transpose_b = bool(raw.get("semantic_attrs", {}).get("transpose_b", False))
        packed_descriptor = variant == "packed_tensor_descriptor_smem_pipeline_gemv"
        if packed_descriptor:
            if packed_layout != "k_major_n8_k16":
                raise CodegenError("Packed tensor-descriptor DenseMatMul requires k_major_n8_k16 RHS storage.")
            if tuple(weight_abi.get("scalar_lane_shape", ())) != (8, 2, 8):
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires typed VectorType(N8,KPack2,KVector8) storage."
                )
            expected_strides = (weight_shape[1] * 128, 128)
            if len(weight_shape) != 2 or weight_strides != expected_strides:
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires a contiguous [K/16,N/8] vector backing."
                )
            if tile_n % 8 or block_k % 16:
                raise CodegenError("Packed tensor-descriptor DenseMatMul tile does not preserve its N8/K16 atoms.")
            # Preserve the vector backing byte order while exposing a
            # 128-byte contiguous TMA axis, matching [N, KPack, KVector]
            # flattened as [KPack, N*KVector].
            descriptor_shape = (*weight_shape, 2, 64)
            descriptor_strides = (*weight_strides, 64, 1)
            descriptor_block_shape = (block_k // 16, tile_n // 8, 2, 64)
        else:
            if packed_layout is not None:
                raise CodegenError("Logical tensor-descriptor DenseMatMul requires an unpacked RHS.")
            if int(weight_abi.get("scalar_lane_count", 1)) != 1:
                raise CodegenError("Logical tensor-descriptor DenseMatMul requires a scalar RHS dtype.")
            if weight_strides[-1] != 1:
                raise CodegenError("Logical tensor-descriptor DenseMatMul requires a contiguous RHS inner axis.")
            if (
                variant
                in {
                    "tensor_descriptor_smem_pipeline_gemv",
                    "tensor_descriptor_smem_pipeline_aux_gemv",
                }
                and not transpose_b
            ):
                raise CodegenError(
                    "Tensor-descriptor Shared pipeline DenseMatMul requires "
                    "transpose_b=True so each TMA tile is contiguous N x K."
                )
            descriptor_shape = weight_shape
            descriptor_strides = weight_strides
            descriptor_block_shape = (tile_n, block_k) if transpose_b else (block_k, tile_n)
        descriptor_offset_bytes = (
            int(weight_abi["pool_byte_offset"]) if str(weight_abi.get("storage")) in {"rdata", "workspace"} else 0
        )
        if descriptor_kind == "table":
            if not packed_descriptor:
                raise CodegenError("DenseMatMul tensor-map tables currently require packed RHS storage.")
            descriptor_requests = (
                packed_distributed_tensor_map_table_request(
                    weight_abi,
                    parameter="weight_descriptor",
                    source=str(weight["runtime_argument"]),
                    offset_bytes=descriptor_offset_bytes,
                    descriptor_shape=descriptor_shape,
                    descriptor_strides=descriptor_strides,
                    block_shape=descriptor_block_shape,
                ),
            )
        elif descriptor_kind == "single":
            descriptor_requests = (
                {
                    "parameter": "weight_descriptor",
                    "source": str(weight["runtime_argument"]),
                    "kind": "single",
                    "offset_bytes": descriptor_offset_bytes,
                    "dtype": str(weight_abi["scalar_dtype"]),
                    "shape": descriptor_shape,
                    "strides": descriptor_strides,
                    "block_shape": descriptor_block_shape,
                    "source_shape_axes": tuple(() for _ in descriptor_shape),
                    "padding": "zero",
                },
            )
        else:
            raise CodegenError(f"DenseMatMul has unsupported descriptor kind {descriptor_kind!r}.")
        geometry = descriptor_kind, packed_descriptor, descriptor_block_shape
    return descriptor_requests, weight_pointer, geometry


def _validate_dense_weight_layout(raw, packed_layout, weight_abi, global_k, global_n):
    if packed_layout is not None:
        if str(packed_layout) != "k_major_n8_k16":
            raise CodegenError(f"TIR DenseMatMul has unsupported packed layout {packed_layout!r}.")
        _verify_k_major_n8_k16_weight(weight_abi, global_n, global_k)
    else:
        weight_shape = _static_shape(weight_abi, "logical_shape")
        if len(weight_shape) != 2:
            raise CodegenError("TIR DenseMatMul logical RHS must be rank two.")
        attrs = raw.get("semantic_attrs", {})
        transpose_b = bool(attrs.get("transpose_b", False))
        # A VectorizedMatMul RHS is the zero-copy N-major lane view of the
        # logical weight: its ABI keeps the packed extents plus the lane
        # count of the packed axis, which is axis zero under transpose_b and
        # axis one otherwise.
        weight_lanes = int(weight_abi.get("scalar_lane_count", 1))
        if weight_lanes != 1:
            if str(raw.get("semantic_op", "")) != "math.vectorized_matmul":
                raise CodegenError(
                    "A typed-vector DenseMatMul RHS requires the semantic math.vectorized_matmul contract."
                )
            rhs_axes = tuple(int(axis) for axis in attrs.get("rhs_axes", ()))
            n_axis = 0 if transpose_b else 1
            if rhs_axes != (n_axis,) or len(weight_abi.get("scalar_lane_shape", ())) != 1:
                raise CodegenError("TIR DenseMatMul generic vector RHS must pack only its logical N axis.")
            packed_n = weight_shape[0] if transpose_b else weight_shape[1]
            if global_n != packed_n * weight_lanes:
                raise CodegenError(
                    "TIR DenseMatMul RHS shape disagrees with its logical MxK @ KxN "
                    f"contract: {weight_shape} (lanes {weight_lanes}) != N {global_n}, K {global_k}."
                )
        else:
            expected = (global_n, global_k) if transpose_b else (global_k, global_n)
            if weight_shape != expected:
                raise CodegenError(
                    "TIR DenseMatMul RHS shape disagrees with its logical MxK @ KxN "
                    f"contract: {weight_shape} != {expected}."
                )
