# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton glu descriptors."""

from __future__ import annotations

from flagmega.codegen.triton.descriptors.tensor_descriptor_planner import packed_distributed_tensor_map_table_request
from flagmega.codegen.triton.renderers.common import _static_shape
from flagmega.errors import CodegenError


def _glu_weight_descriptor_geometry(packed_layout, block_k, tile_n, raw):
    if packed_layout != "k_major_n8_k16":
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu requires k_major_n8_k16 weights."
        )
    descriptor_shape = None
    descriptor_strides = None
    descriptor_requests = []
    descriptor_block_shape = (block_k // 16, tile_n // 8, 2, 64)
    descriptor_kind = str(
        raw["parameters"].get("descriptor_kind", "single")
    )
    if descriptor_kind not in {"single", "table"}:
        raise CodegenError(
            "Packed descriptor DenseMatMulGlu has unsupported descriptor "
            f"kind {descriptor_kind!r}."
        )
    return descriptor_shape, descriptor_strides, descriptor_requests, descriptor_block_shape, descriptor_kind


def _bind_glu_weight_descriptors(
    gate_weight,
    up_weight,
    raw,
    result,
    descriptor_kind,
    descriptor_shape,
    descriptor_strides,
    descriptor_requests,
    descriptor_block_shape,
):
    for parameter, binding in (
        ("gate_weight_descriptor", gate_weight),
        ("up_weight_descriptor", up_weight),
    ):
        abi = binding["abi"]
        device_view = raw.get("readonly_device_views", {}).get(parameter.removesuffix("_descriptor"))
        if device_view is not None:
            from flagmega.codegen.triton.layout.platforms.nvidia.readonly_layout import OwnerMajorWeightView
            if not isinstance(device_view, OwnerMajorWeightView):
                raise CodegenError("Readonly descriptor requires a validated typed device view.")
            abi = device_view.resolve(abi)
            result.setdefault("device_weight_layouts", {})[parameter] = device_view.to_data()
        # Same contract the DenseMatMul descriptor path states: a table
        # names one resident owner component per entry, so it describes the
        # local shape of whatever storage the weight has, while a single map
        # spans the canonical tensor and needs canonical storage.
        chip_local_table = (
            descriptor_kind == "table"
            and str(abi.get("storage_kind"))
            in {"compact_per_chip", "compact_per_owner"}
        )
        if (
            not chip_local_table
            and str(abi.get("coordinate_space")) != "canonical_global"
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires canonical-global "
                "weight storage."
            )
        weight_shape = _static_shape(
            abi,
            "local_capacity_shape" if chip_local_table else "logical_shape",
        )
        weight_strides = _static_shape(abi, "scalar_storage_strides")
        lane_shape = tuple(abi.get("scalar_lane_shape", ()))
        if lane_shape == (8, 2, 8) and len(weight_shape) == 2:
            expected_strides = (weight_shape[1] * 128, 128)
            current_shape = (*weight_shape, 2, 64)
            current_strides = (*weight_strides, 64, 1)
        elif (
            not lane_shape
            and len(weight_shape) == 4
            and weight_shape[-2:] == (2, 64)
        ):
            expected_strides = (weight_shape[1] * 128, 128, 64, 1)
            current_shape = weight_shape
            current_strides = weight_strides
        else:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires either typed "
                "VectorType(N8,KPack2,KVector8) weights or canonical "
                "physical [K/16,N/8,2,64] weights."
            )
        if weight_strides != expected_strides:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires contiguous "
                "[K/16,N/8,2,64] scalar backing."
            )
        if descriptor_shape is not None and (
            current_shape != descriptor_shape
            or current_strides != descriptor_strides
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu gate/up weights must have "
                "identical physical geometry."
            )
        descriptor_shape = current_shape
        descriptor_strides = current_strides
        offset_bytes = (
            int(abi["pool_byte_offset"])
            if str(abi.get("storage")) in {"rdata", "workspace"}
            else 0
        )
        if descriptor_kind == "table":
            descriptor_requests.append(
                packed_distributed_tensor_map_table_request(
                    abi,
                    parameter=parameter,
                    source=str(binding["runtime_argument"]),
                    offset_bytes=offset_bytes,
                    descriptor_shape=current_shape,
                    descriptor_strides=current_strides,
                    block_shape=descriptor_block_shape,
                )
            )
        else:
            descriptor_requests.append({
                "parameter": parameter,
                "source": str(binding["runtime_argument"]),
                "kind": "single",
                "offset_bytes": offset_bytes,
                "dtype": str(abi["scalar_dtype"]),
                "shape": current_shape,
                "strides": current_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in current_shape),
                "padding": "zero",
            })
    return descriptor_shape, descriptor_strides
