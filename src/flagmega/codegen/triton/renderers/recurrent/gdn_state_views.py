# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gdn state views."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _buffers,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _tensor_type,
)
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _corex_gdn_tiles, _has_corex_gdn_tiles
from flagmega.errors import CodegenError
from flagmega.ir import DType


def _corex_recurrent_tiles(raw, result, scratch, context):
    if not _has_corex_gdn_tiles(raw, "gdn_recurrent"):
        return {}
    if (not context["uniform_projection_rows"] or (context["head_block"], context["value_tile"]) != (128, 4)
            or context["projection_tile"] != 128 or (context["local_m"] != 1 and "active_rows" not in context)):
        raise CodegenError("CoreX GDN recurrence requires one complete head of unchanged four-value tiles.")
    tokens = _tensor_type(result["abi"]).tensor.shape[0]
    inputs = {
        "qkv": (DType.BFLOAT16, (tokens, 8192)),
        "z": (DType.BFLOAT16, (tokens, 4096)),
        "projection_input": (DType.BFLOAT16, (tokens, 2048)),
        "b_weight": (DType.BFLOAT16, (32, 2048)),
        "a_weight": (DType.BFLOAT16, (32, 2048)),
        "a_log": (DType.FLOAT32, (32,)),
        "dt_bias": (DType.FLOAT32, (32,)),
        "norm_weight": (DType.FLOAT32, (128,)),
    }
    views = {name: (_buffer(raw, "inputs", name), spec) for name, spec in inputs.items()}
    views.update(result=(result, (DType.BFLOAT16, (tokens, 4096))),
                 core_scratch=(scratch, (DType.FLOAT32, (32, 128))))
    return _corex_gdn_tiles(raw, "gdn_recurrent", result, views, {"recurrent", "result", "core_scratch"})


def _bind_contiguous_gdn_state(raw, result_abi, local_shape, result_context, b_encoding, a_encoding, local_m):
    if (raw.get("platform") != "ascend" or result_abi.get("owner_count", 1) != 1
            or local_shape != _static_shape(result_abi, "logical_shape")):
        raise CodegenError("Contiguous GDN requires one owner with complete value heads.")
    key_dim, value_dim = result_context["key_dim"], result_context["value_dim"]
    value_block = _next_power_of_two(value_dim)
    blocks = max(1, result_context["projection_dim"] // 32)
    result_context.update(
        head_block=_next_power_of_two(key_dim),
        head_value_block=value_block,
        value_tile=min(result_context["value_tile"], value_block),
        projection_blocks=max(2, min(64, _next_power_of_two(blocks))),
        num_stages=int(raw["parameters"]["num_stages"]),
        paired_projection=b_encoding == a_encoding and b_encoding in (None, "Q4_0", "Q8_0"),
    )
    params = raw["parameters"]
    if params.get("gdn_q4_gates"):
        if local_m != 1 or b_encoding != "Q4_0" or a_encoding != "Q4_0" or blocks < 16:
            raise CodegenError("Ascend packed GDN gates require one token and complete Q4_0 tiles.")
        result_context["gdn_q4_gates"] = True
    if params.get("gdn_split_v"):
        from flagmega.codegen.triton.implementation import (
            ASCEND_GDN_CORE_ROWS_PER_LINE,
            ascend_gdn_v_split_geometry,
        )

        cores = params["gdn_vector_cores"]
        geometry = ascend_gdn_v_split_geometry(result_context["value_heads"], value_dim, cores)
        if (not result_context.get("gdn_q4_gates") or geometry is None
                or (params["gdn_v_splits"], params["gdn_split_tile"]) != (geometry[0], geometry[-1])):
            raise CodegenError("Invalid Ascend split-V GDN geometry or projection encoding.")
        splits, base_rows, extra_lines, tile = geometry
        prepare = params["gdn_prepare_heads"]
        result_context.update(
            gdn_split_v=True, gdn_prepare_heads=prepare, gdn_v_splits=splits,
            gdn_split_tile=tile, gdn_vector_cores=cores,
            split_line_rows=base_rows, split_extra_lines=extra_lines,
            split_rows_per_line=ASCEND_GDN_CORE_ROWS_PER_LINE,
            split_core=_pointer(_buffer(raw, "workspaces", "split_core")),
        )
        if prepare:
            result_context.update({
                name: _pointer(_buffer(raw, "workspaces", name))
                for name in ("head_gates", "head_qk")
            })


def _gdn_view_alignment(name, itemsize, direct_v3, phased, core_v5, phased_scratch):
    alignment = itemsize
    if (direct_v3 or phased) and name in {"core_scratch", "norm_weight", "z", "result"}:
        alignment = 16
    if core_v5 and name == "recurrent":
        alignment = 16
    if phased and name in phased_scratch:
        alignment = 128
    if phased and name in {"b_weight", "a_weight"}:
        alignment = 4
    return alignment


def _bind_gdn_whole_head_sm90(raw, views, implementation):
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_DIRECT_V3,
        SM90_PHASED_IMPLEMENTATIONS,
        SM90_PHASED_V5,
        matches_sm90_direct_arithmetic,
        sm90_direct_views_for,
        sm90_head_geometry,
        sm90_phased_scratch_for,
        sm90_value_tile,
    )
    from flagmega.ir import VectorType
    from flagmega.ir.types.dim_expr import Dimension, try_div_exactly

    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    preprojected = attrs.get("preprojected_gates", False)
    geometry = sm90_head_geometry(attrs)
    key_heads, value_heads, key_dim, value_dim = geometry.values()
    _, k = _static_shape(views["projection_input"]["abi"], "logical_shape")
    tile = sm90_value_tile(implementation, value_dim)
    if (key_heads < 1 or value_heads < 1 or value_heads % key_heads or value_dim % tile
            or k < 256 or k % 256 or implementation is SM90_PHASED_V5 and k % 512
            or any(dim < 32 or dim & (dim - 1) for dim in (key_dim, value_dim))):
        raise CodegenError("Invalid SM90 whole-head dimensions.")
    slices = value_dim // tile
    tasks = value_heads * slices
    prep_grid = (1 if preprojected else 2) * value_heads + 2 * key_heads
    partials = slices * params["num_warps"] if implementation is SM90_DIRECT_V3 else slices
    direct_views = sm90_direct_views_for(**geometry, k=k, partials=partials, preprojected=preprojected)
    phased_scratch = sm90_phased_scratch_for(**geometry)
    if (raw["semantic_op"] != "nn.gdn_recurrent_core"
            or raw["implementation"] != implementation.id
            or tuple(params["tile_state"]) != (key_dim, tile)
            or params["num_warps"] != implementation.parameters["num_warps"]
            or not matches_sm90_direct_arithmetic(raw["semantic_attrs"])):
        raise CodegenError("Invalid SM90 direct whole-head recurrence contract.")

    phased = implementation in SM90_PHASED_IMPLEMENTATIONS
    core_v5 = implementation is SM90_PHASED_V5
    q8 = params.get("q8_1_epilogue", False)
    result_spec = {}
    if q8:
        if not core_v5 or value_dim != 128:
            raise CodegenError("GDN Q8_1 output requires the 128-channel phased norm.")
        result_spec["result"] = (DType.UINT8, (1, value_heads * value_dim // 32 * 36))
    if phased and (params["prep_grid"] != prep_grid or any(
            params[key] != expected for key, expected in implementation.parameters.items()
    )):
        raise CodegenError("Invalid SM90 phased recurrence launch parameters.")
    ranges = {}
    for name, binding in views.items():
        dtype, shape = (phased_scratch | direct_views | result_spec)[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        alignment = _gdn_view_alignment(
            name, scalar.itemsize, implementation is SM90_DIRECT_V3, phased, core_v5, phased_scratch,
        )
        if (_static_shape(abi, "local_capacity_shape") != shape or _static_shape(abi, "logical_shape") != shape
                or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != identity
                or abi["coordinate_space"] != "canonical_global"
                or abi["scalar_dtype"] != scalar.value or tuple(abi["scalar_lane_shape"]) != lanes
                or abi["memory_sharing_scope"] != "chip" or abi["owner_count"] != 1
                or abi.get("placement_owner_count", 1) != 1 or abi["component_stride_scalar_elements"]
                or abi.get("pool_scope_stride_bytes", 0) or offset < 0 or offset % alignment):
            raise CodegenError(f"SM90 direct GDN requires a complete contiguous CHIP view for {name!r}.")
        nbytes = prod(shape) * dtype.itemsize
        start, end = offset, offset + nbytes
        if "view_byte_offset" in abi:
            # Decode passes the layer index into the reused function. Prove
            # that the external ref still selects an aligned full-state slab.
            view = Dimension.from_data(abi["view_byte_offset"])
            if (name != "recurrent" or abi["memory_space"] != "external"
                    or view.minimum is None or view.minimum < 0 or view.maximum is None
                    or try_div_exactly(view, nbytes) is None):
                raise CodegenError(f"SM90 direct GDN has an unsupported indexed view for {name!r}.")
            start += view.minimum
            end += view.maximum
        ranges[name] = (binding["runtime_argument"], start, end)

    for src, dst in zip(_buffers(raw, "inputs", "state"), _buffers(raw, "outputs", "result_1"), strict=True):
        if _pointer(src) != _pointer(dst) or src["abi"]["physical_buffer"] != dst["abi"]["physical_buffer"]:
            raise CodegenError("SM90 direct GDN requires the existing convolution and recurrent state aliases.")
    scratch_names = phased_scratch if phased else ("core_scratch", "partial_ss", "head_arrival_counter")
    for name in ("recurrent", "result", *scratch_names):
        if name not in ranges:
            continue
        base, start, end = ranges[name]
        if any(other != name and base == other_base and start < other_end and other_start < end
               for other, (other_base, other_start, other_end) in ranges.items()):
            raise CodegenError(f"SM90 direct GDN writable view {name!r} overlaps another live view.")

    return {
        **{name: _pointer(binding) for name, binding in views.items()},
        "whole_head_cta": True,
        "q8_1_epilogue": q8,
        "preprojected_gates": preprojected,
        "grouped_value_heads": attrs.get("value_head_order", "grouped") == "grouped",
        "direct_grid": tasks,
        **geometry, "projection_k": k,
        "direct_warps": params["num_warps"],
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "epsilon": repr(float(attrs["epsilon"])),
        **({"phased_whole_head": True,
            "state_eviction_policy": repr(params.get("state_eviction_policy", "")),
            "phase_launches": (
                ("prep", prep_grid, params["prep_warps"]),
                ("core", tasks, params["num_warps"]),
                ("norm", value_heads, 1),
            )} if phased else {}),
        **({"whole_head_core_operands": {
            name: _pointer(views[name])
            for name in ("recurrent", "qkv", "qk_norm_scratch", "gate_scratch", "core_scratch")
        },
            "state_load_modifier": repr(params["state_load_modifier"]),
            "state_store_modifier": repr(params["state_store_modifier"]),
        } if core_v5 else {}),
        "task_partition": {
            "tasks_per_owner": tasks,
            "owner_extent": value_heads * value_dim, "task_extent": params["tile_state"][1],
            "disjoint_writes": True,
        },
    }


def _bind_gdn_head_cta(raw, context, views):
    from flagmega.codegen.triton.candidates.recurrent import gdn_head_cta as contract
    from flagmega.ir import VectorType

    implementation = contract.SM120_IMPLEMENTATION
    if (raw["semantic_op"] != "nn.gdn_recurrent_core" or raw["variant"] != implementation.variant
            or tuple(raw["parameters"]["tile_state"]) != implementation.parameters["tile_state"]
            or any(raw["parameters"].get(key) != implementation.parameters[key]
                   for key in ("projection_tile", "num_warps"))
            or raw["facts"].get("internal_grid_barriers") != 0 or raw["facts"].get("requires")
            or not contract.matches_arithmetic(raw["semantic_attrs"]) or not context["uniform_projection_rows"]):
        raise CodegenError("Invalid SM120 whole-head recurrence call or projection row map.")

    attrs = raw["semantic_attrs"]
    expected_views = contract.views_for(attrs, context["projection_dim"])
    ranges = {}
    for name, binding in views.items():
        dtype, shape = expected_views[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        if (
            _static_shape(abi, "local_capacity_shape") != shape
            or _static_shape(abi, "logical_shape") != shape
            or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
            or tuple(abi["scalar_storage_strides"]) != strides
            or tuple(abi["storage_coordinate_expressions"]) != identity
            or tuple(abi["logical_coordinate_expressions"]) != identity
            or abi["scalar_dtype"] != scalar.value
            or abi["scalar_itemsize"] != scalar.itemsize
            or tuple(abi["scalar_lane_shape"]) != lanes
            or abi["scalar_lane_count"] != prod(lanes)
            or abi["memory_sharing_scope"] != "chip"
            or abi["owner_count"] != 1
            or abi.get("placement_owner_count", 1) != 1
            or abi["component_stride_scalar_elements"]
            or abi.get("pool_scope_stride_bytes", 0)
            or "view_byte_offset" in abi
            or binding.get("address_arguments")
            or offset < 0
            or offset % scalar.itemsize
        ):
            raise CodegenError(f"Whole-head GDN requires a complete contiguous CHIP view for {name!r}.")
        ranges[name] = (binding["runtime_argument"], offset, offset + prod(shape) * dtype.itemsize)

    if any(
        _pointer(source) != _pointer(destination)
        or source["abi"]["physical_buffer"] != destination["abi"]["physical_buffer"]
        for source, destination in zip(
            _buffers(raw, "inputs", "state"), _buffers(raw, "outputs", "result_1"), strict=True
        )
    ):
        raise CodegenError("Whole-head GDN requires the existing convolution and recurrent state aliases.")
    for name in ("recurrent", "core_scratch", "result"):
        base, start, end = ranges[name]
        if any(other != name and base == other_base and start < other_end and other_start < end
               for other, (other_base, other_start, other_end) in ranges.items()):
            raise CodegenError(f"Whole-head GDN writable view {name!r} overlaps another live view.")

    return {
        "whole_head_cta": True,
        "local_capacity": attrs["value_head_dim"],
        "global_projection_value": "recurrent_head_start + recurrent_start",
        "task_partition": {
            "tasks_per_owner": attrs["num_value_heads"],
            "owner_extent": attrs["num_value_heads"] * attrs["value_head_dim"],
            "task_extent": attrs["value_head_dim"],
            "disjoint_writes": True,
        },
    }
