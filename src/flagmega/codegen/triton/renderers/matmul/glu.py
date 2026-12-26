# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Glu."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
)
from flagmega.codegen.triton.renderers.matmul.gemv import _bf16_row_vector_width as _bf16_row_vector_width
from flagmega.codegen.triton.renderers.matmul.gemv import _split_n_gemv_call as _split_n_gemv_call
from flagmega.codegen.triton.renderers.matmul.glu_descriptors import (
    _bind_glu_weight_descriptors as _bind_glu_weight_descriptors,
)
from flagmega.codegen.triton.renderers.matmul.glu_descriptors import (
    _glu_weight_descriptor_geometry as _glu_weight_descriptor_geometry,
)
from flagmega.codegen.triton.renderers.matmul.glu_pipeline import _configure_glu_pipeline as _configure_glu_pipeline
from flagmega.codegen.triton.renderers.matmul.glu_pipeline import (
    _configure_glu_staged_workspaces as _configure_glu_staged_workspaces,
)
from flagmega.codegen.triton.renderers.matmul.weight_access import _dense_weight_access as _dense_weight_access
from flagmega.codegen.triton.renderers.matmul.weight_access import (
    _verify_k_major_n8_k16_weight as _verify_k_major_n8_k16_weight,
)
from flagmega.errors import CodegenError


def _dense_matmul_glu_call(raw) -> dict[str, object]:
    variant = str(raw["variant"])
    if variant == "split_n_gemv":
        return _split_n_gemv_call(raw)
    source = _buffer(raw, "inputs", "value")
    gate_weight = _buffer(raw, "inputs", "gate_weight")
    up_weight = _buffer(raw, "inputs", "up_weight")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    result_abi = result["abi"]
    # M==1 is decode; M>1 (prefill) wraps the fused gate/up gemv in a token-row
    # loop (dense_glu_local_m); the gate/up weights are shared across rows.
    source_local_shape = _static_shape(source_abi, "local_capacity_shape")
    local_m = prod(source_local_shape[:-1], start=1)
    row_coordinate = "dense_glu_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_glu_local_k_offsets", owner="DenseMatMulGlu input",
        row_coordinate=row_coordinate,
    )
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_glu_local_n_offsets", owner="DenseMatMulGlu result",
        row_coordinate=row_coordinate,
    )
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    packed_layout = raw["parameters"].get("packed_layout")
    if packed_layout is not None:
        if str(packed_layout) != "k_major_n8_k16":
            raise CodegenError(
                f"TIR DenseMatMulGlu has unsupported packed layout {packed_layout!r}."
            )
        for binding in (gate_weight, up_weight):
            _verify_k_major_n8_k16_weight(binding["abi"], global_n, global_k)
    else:
        expected = (global_n, global_k)
        for binding in (gate_weight, up_weight):
            if _static_shape(binding["abi"], "logical_shape") != expected:
                raise CodegenError(
                    "TIR DenseMatMulGlu logical weights must be [N, K]."
                )
    gate_weight_pointer, gate_weight_offset = _dense_weight_access(
        gate_weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=True,
        local_n="dense_glu_local_n_offsets[:, None]",
        local_k="dense_glu_local_k_offsets[None, :]",
        global_n="dense_glu_global_n[:, None]",
        global_k="dense_glu_global_k[None, :]",
    )
    up_weight_pointer, up_weight_offset = _dense_weight_access(
        up_weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=True,
        local_n="dense_glu_local_n_offsets[:, None]",
        local_k="dense_glu_local_k_offsets[None, :]",
        global_n="dense_glu_global_n[:, None]",
        global_k="dense_glu_global_k[None, :]",
    )
    helper_by_variant = {
        "ordered_mma": "",
        "gemv": "_flagmega_dense_matmul_glu_gemv_accumulate",
        "packed_k_major_gemv": (
            "_flagmega_dense_matmul_glu_packed_k_major_gemv_accumulate"
        ),
        "packed_tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_glu_packed_tensor_descriptor_"
            "smem_pipeline_accumulate"
        ),
    }
    variant = str(raw["variant"])
    try:
        accumulate_helper = helper_by_variant[variant]
    except KeyError as error:
        raise CodegenError(
            f"TIR DenseMatMulGlu variant {variant!r} has no local-shard template ABI."
        ) from error
    block_k = _bounded_vector_tile(
        raw["parameters"]["block_k"],
        source_domain["capacity"],
        name="DenseMatMulGlu reduction tile",
    )
    tile_n = _bounded_vector_tile(
        raw["parameters"]["tile_n"],
        result_domain["capacity"],
        name="DenseMatMulGlu output tile",
    )
    if variant == "ordered_mma":
        tile_n = max(8, tile_n)
    if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
        # A TMA tile is a selected physical Shared/descriptor ABI, not just a
        # register-vector bound. Tail owners mask outputs; they must not shrink
        # the tile and silently change the declared Shared allocation shape.
        tile_n = int(raw["parameters"]["tile_n"])
    result = {
        "source": _pointer(source),
        "local_m_capacity": local_m,
        "active_m": _active_prefix_size(result_abi, -1),
        "result_writer_active": _canonical_writer_active(result_abi),
        "round_activation": bool(raw.get("semantic_attrs", {}).get("round_activation", True)),
        "gate_clamp_max": raw.get("semantic_attrs", {}).get("gate_clamp_max"),
        "up_clamp": raw.get("semantic_attrs", {}).get("up_clamp"),
        "gate_weight": gate_weight_pointer,
        "up_weight": up_weight_pointer,
        "result": _pointer(result),
        "local_m": local_m,
        "local_k_capacity": source_domain["capacity"],
        "local_n_capacity": result_domain["capacity"],
        "source_active": source_domain["active"],
        "source_owner_active": source_domain["owner_active"],
        "source_active_extent": source_domain["physical_active_extent"],
        "source_lane_count": source_domain["lane_count"],
        "result_active": result_domain["active"],
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "global_k": source_domain["global_scalar"],
        "global_n": result_domain["global_scalar"],
        "global_n_size": global_n,
        "gate_weight_offset": gate_weight_offset,
        "up_weight_offset": up_weight_offset,
        "packed_layout": None if packed_layout is None else str(packed_layout),
        "accumulate_helper": accumulate_helper,
        "block_k": block_k,
        "tile_n": tile_n,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }
    if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
        descriptor_shape, descriptor_strides, descriptor_requests, descriptor_block_shape, descriptor_kind = (
            _glu_weight_descriptor_geometry(packed_layout, block_k, tile_n, raw)
        )
        descriptor_shape, descriptor_strides = _bind_glu_weight_descriptors(
            gate_weight,
            up_weight,
            raw,
            result,
            descriptor_kind,
            descriptor_shape,
            descriptor_strides,
            descriptor_requests,
            descriptor_block_shape,
        )
        if tile_n % 8 or block_k % 16:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu tile does not preserve N8/K16 atoms."
            )
        if descriptor_kind == "table":
            descriptor_n_offset = "dense_glu_local_n_start"
            descriptor_k_offset = "dense_glu_local_k_start"
        else:
            descriptor_n_offset = _scalar_last_axis_domain(
                result_abi,
                "dense_glu_local_n_start",
                owner="DenseMatMulGlu descriptor result",
            )["global_scalar"]
            descriptor_k_offset = _scalar_last_axis_domain(
                source_abi,
                "dense_glu_local_k_start",
                owner="DenseMatMulGlu descriptor input",
            )["global_scalar"]
        lhs_stage_extent, pipeline, workspaces, consumer_warps, worker_width = _configure_glu_pipeline(
            raw,
            block_k,
            tile_n,
            result,
            descriptor_requests,
            descriptor_k_offset,
            descriptor_n_offset,
            descriptor_block_shape,
            descriptor_kind,
        )
        _configure_glu_staged_workspaces(
            result,
            pipeline,
            descriptor_block_shape,
            lhs_stage_extent,
            workspaces,
            source_domain,
            consumer_warps,
            worker_width,
        )
    return result
