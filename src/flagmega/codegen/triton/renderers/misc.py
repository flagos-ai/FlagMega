# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Misc call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import Mapping
from flagmega.codegen.triton.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _buffer,
    _local_domain,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed import (
    _canonical_writer_active,
    _chip_local_owner_group,
    _mesh_coordinate,
    _owner_local_operand_offset,
    _tensor_output_writer_active,
)
from flagmega.errors import CodegenError
from math import prod


def _embedding_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.fusion import producer_post_program
    indices = _buffer(raw, "inputs", "indices")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 2:
        raise CodegenError("TIR embedding requires token and feature axes.")
    lanes = int(result_abi.get("scalar_lane_count", 1))
    encoding = raw.get("semantic_attrs", {}).get("weight_encoding")
    if encoding is not None:
        declared = tuple(raw.get("semantic_attrs", {}).get("output_lanes", ()))
        if (encoding not in {"IQ4_NL", "IQ4_XS", "Q4_K", "Q8_0"} or weight["abi"].get("scalar_dtype") != "uint8"
                or tuple(weight["abi"].get("scalar_lane_shape", ()))
                or (result_abi.get("scalar_dtype") != raw.get("semantic_attrs", {}).get("output_data_type", "bfloat16")
                    and not raw.get("semantic_attrs", {}).get("post_ops"))
                or tuple(result_abi.get("scalar_lane_shape", ())) != declared
                or lanes != prod(declared)):
            raise CodegenError("Native embedding requires scalar UINT8 rows and the declared output lanes and dtype.")
    if encoding is None and (tuple(weight["abi"].get("scalar_lane_shape", ())) != tuple(result_abi.get("scalar_lane_shape", ()))):
        raise CodegenError("Embedding weight and output must have identical vector element lanes.")
    local_feature = "local_offsets" if lanes == 1 else f"(local_offsets // {lanes})"
    lane_coordinate = None if lanes == 1 else f"(local_offsets % {lanes})"
    coordinates = ("embedding_row", local_feature)
    global_token = emit_logical_coordinate(result_abi, 0, coordinates)
    global_feature = emit_logical_coordinate(result_abi, 1, coordinates)
    if encoding is not None and lanes > 1:
        global_feature = f"(({global_feature}) * {lanes} + ({lane_coordinate}))"
    weight_abi = weight["abi"]
    weight_space = str(weight_abi["coordinate_space"])
    if encoding is not None:
        if weight_space != "canonical_global":
            raise CodegenError("Native embedding decoding requires canonical complete byte rows.")
        weight_offset = "0"
    elif weight_space == "canonical_global":
        # The table spans the whole vocabulary, so the row address is global.
        weight_offset = emit_global_scalar_offset(
            weight_abi, ("token_id", global_feature), lane_coordinate=lane_coordinate,
        )
    elif weight_space in {"local", "parent_shard_local"}:
        # A chip-compact table still holds every vocabulary row: the
        # distributed provider keeps that axis broadcast because a token id is a
        # runtime value no single owner can answer for.  Only the feature axis
        # is split, and it is projected exactly onto the output's feature
        # policy, so this owner reads the features it also writes and the local
        # feature coordinate addresses them directly.
        weight_offset = emit_local_scalar_offset(
            weight_abi, ("token_id", local_feature), lane_coordinate=lane_coordinate,
        )
    else:
        raise CodegenError(
            "Embedding lookup requires a canonical or chip-local vocabulary "
            f"table, got coordinate space {weight_space!r}."
        )
    padding_idx = raw.get("semantic_attrs", {}).get("padding_idx")
    if padding_idx is not None and int(padding_idx) < 0:
        padding_idx = int(padding_idx) + _static_shape(weight_abi, "logical_shape")[0]
    hidden = _static_shape(weight_abi, "logical_shape")[1]
    block_bytes = 0
    if encoding is not None:
        from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements

        block_bytes = BLOCK_BYTES[encoding]
        if hidden % block_bytes:
            raise CodegenError("Native GGUF embedding has an incomplete packed row.")
        if encoding == "Q8_0" and tuple(weight_abi["scalar_storage_strides"])[-1] != 1:
            raise CodegenError("Q8_0 embedding requires contiguous bytes within each row.")
        hidden = hidden // block_bytes * block_elements(encoding)
    post = producer_post_program(raw, "value")
    local_capacity = local_shape[-1] * lanes
    tile = int(raw["parameters"]["elements_per_program"])
    if encoding == "Q8_0" and local_shape[0] == 1 and not post.get("fusion_post_lines"):
        # Decode the selected row in one pass for the usual decode widths.
        tile = max(tile, min(2048, 1 << (local_capacity - 1).bit_length()))
    return {
        **post,
        "indices": _pointer(indices),
        "indices_offset": _owner_local_operand_offset(indices["abi"], (global_token,)),
        "rows": local_shape[0],
        "local_m": local_shape[0],
        "row_active": f"(embedding_row < ({emit_active_extent(result_abi, 0)}))",
        "weight": _pointer(weight),
        "result": _pointer(result),
        "local_capacity": local_capacity,
        "active": f"({emit_active_extent(result_abi, 1)}) * {lanes}",
        "weight_offset": weight_offset,
        "native_weight_row_offset": (
            emit_global_scalar_offset(weight_abi, ("token_id", "0"))
            if encoding is not None else None
        ),
        "global_feature": global_feature,
        "result_offset": emit_local_scalar_offset(
            result_abi, coordinates, lane_coordinate=lane_coordinate,
        ),
        "writer_active": _tensor_output_writer_active(result_abi),
        "tile": tile,
        "vocab_size":
        _static_shape(weight_abi, "logical_shape")[0],
        "padding_idx":
        -1 if padding_idx is None else int(padding_idx),
        "weight_encoding":
        encoding,
        "weight_scalar_dtype": _triton_dtype(str(weight_abi["scalar_dtype"])),
        "native_value_type": _triton_dtype(raw.get("semantic_attrs", {}).get("output_data_type", "bfloat16")),
        "weight_block_bytes":
        block_bytes,
        "weight_hidden":
        hidden,
    }


def _ple_short_conv_call(raw) -> dict[str, object]:
    channel_tile = raw["parameters"].get("channel_tile")
    value = _buffer(raw, "inputs", "value")
    history = _buffer(raw, "inputs", "history")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result_0")
    updated = _buffer(raw, "outputs", "result_1")
    residuals = tuple(
        buf for item in raw["inputs"]
        if item["formal"] == "residuals" or item["formal"].startswith("residuals_")
        for buf in item["buffers"]
    )
    for binding in (value, history, weight, result, updated):
        abi = binding["abi"]
        if _static_shape(abi, "logical_shape") != _static_shape(abi, "local_capacity_shape"):
            raise CodegenError("PLE dilated convolution requires complete owner-local tensors.")
    rows, width = _static_shape(history["abi"], "logical_shape")
    _, _, taps = _static_shape(weight["abi"], "logical_shape")
    value_shape = _static_shape(value["abi"], "logical_shape")
    for binding in residuals:
        abi = binding["abi"]
        if (_static_shape(abi, "logical_shape") != value_shape
                or _static_shape(abi, "local_capacity_shape") != value_shape
                or _static_shape(abi, "scalar_storage_strides") != (width, 1)
                or int(abi.get("scalar_lane_count", 1)) != 1
                or abi["scalar_dtype"] != value["abi"]["scalar_dtype"]):
            raise CodegenError("PLE convolution residuals must match the contiguous owner-local stream value.")
    return {"value": _pointer(value), "history": _pointer(history), "weight": _pointer(weight),
            "result": _pointer(result), "updated": _pointer(updated), "rows": rows, "width": width,
            "residuals": tuple(map(_pointer, residuals)),
            "result_dtype": _triton_dtype(str(result["abi"]["scalar_dtype"])),
            "tile": min(256, _next_power_of_two(width)) if channel_tile is None else channel_tile,
            "channel_sharded": channel_tile is not None, "taps": taps,
            "dilation": int(raw["semantic_attrs"]["dilation"]),
            "writer_active": _tensor_output_writer_active(result["abi"])}


def _ple_group_call(raw, inputs, outputs, group_shape):
    bindings = {name: _buffer(raw, "inputs", name) for name in inputs}
    bindings.update((name, _buffer(raw, "outputs", name)) for name in outputs)
    for binding in bindings.values():
        abi = binding["abi"]
        shape = _static_shape(abi, "logical_shape")
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (shape != _static_shape(abi, "local_capacity_shape")
                or _static_shape(abi, "scalar_storage_strides") != strides):
            raise CodegenError("Grouped PLE requires complete contiguous tensors.")
    batch, groups, width = group_shape
    minimum_tile = raw["parameters"]["tile_d"]
    return {
        **{name: _pointer(binding) for name, binding in bindings.items()},
        "groups": groups, "tasks": batch * groups, "width": width,
        "tile": _next_power_of_two(max(minimum_tile, width)),
        "independent": "task_mapping" in raw["parameters"],
        "writer_active": _tensor_output_writer_active(bindings[outputs[0]]["abi"]),
    }


def _ple_grouped_gate_call(raw):
    inputs = ("key", "query", "key_scale", "query_scale")
    shape = _static_shape(_buffer(raw, "inputs", "key")["abi"], "logical_shape")
    call = _ple_group_call(raw, inputs, ("result",), shape)
    for name in ("key_scale", "query_scale"):
        call[f"{name}_broadcast"] = _static_shape(_buffer(raw, "inputs", name)["abi"], "logical_shape")[0] == 1
    for name in ("key_epsilon", "query_epsilon", "dot_scale"):
        call[name] = repr(float(raw["semantic_attrs"][name]))
    return call


def _ple_gated_norm_call(raw):
    inputs = ("gate", "value", "conv_scale")
    batch, groups = _static_shape(_buffer(raw, "inputs", "gate")["abi"], "logical_shape")
    _, width = _static_shape(_buffer(raw, "inputs", "value")["abi"], "logical_shape")
    call = _ple_group_call(raw, inputs, ("result_0", "result_1"), (batch, groups, width))
    call["conv_scale_broadcast"] = _static_shape(_buffer(raw, "inputs", "conv_scale")["abi"], "logical_shape")[0] == 1
    call["epsilon"] = repr(float(raw["semantic_attrs"]["epsilon"]))
    return call


def _ple_gate_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    shape = _static_shape(value["abi"], "logical_shape")
    for binding in (value, result):
        if shape != _static_shape(binding["abi"], "local_capacity_shape"):
            raise CodegenError("PLE scalar gates require complete owner-local tensors.")
    count = prod(shape)
    return {"value": _pointer(value), "result": _pointer(result), "count": count,
            "tile": _next_power_of_two(count), "writer_active": _tensor_output_writer_active(result["abi"])}


def _greedy_sample_call(raw) -> dict[str, object]:
    logits = _buffer(raw, "inputs", "logits")
    result = _buffer(raw, "outputs", "result")
    partial_max = _buffer(raw, "workspaces", "partial_max")
    partial_index = _buffer(raw, "workspaces", "partial_index")
    logits_abi = logits["abi"]
    if raw["variant"] == "sm120_two_pass":
        batch, vocab = _static_shape(logits_abi, "logical_shape")
        tile = int(raw["parameters"]["vocab_tile"])
        partials = (vocab + tile - 1) // tile
        result_abi = result["abi"]
        if (not 1 <= batch <= 6
                or _static_shape(logits_abi, "local_capacity_shape") != (batch, vocab)
                or tuple(logits_abi["scalar_storage_strides"]) != (vocab, 1)
                or logits_abi["owner_count"] != 1 or result_abi["owner_count"] != 1
                or _static_shape(result_abi, "local_capacity_shape") != (batch,)
                or tuple(result_abi["scalar_storage_strides"]) != (1,)
                or any(_static_shape(b["abi"], "local_capacity_shape") != (batch, partials)
                       or tuple(b["abi"]["scalar_storage_strides"]) != (partials, 1)
                       for b in (partial_max, partial_index))):
            raise CodegenError("Ordinary greedy sampling requires complete contiguous logits and workspaces.")
        return dict(logits=_pointer(logits), result=_pointer(result), partial_max=_pointer(partial_max),
                    partial_index=_pointer(partial_index), vocab_size=vocab, tile=tile, partials=partials,
                    batch=batch, finalize_tile=_next_power_of_two(partials))
    local_shape = _static_shape(logits_abi, "local_capacity_shape")
    coordinates = ("batch_local", "vocab_offsets")
    output_domain = _local_domain(result["abi"], "result_batch")
    distributed = logits_abi.get("distributed_type")
    hierarchy = tuple(distributed["placement"]["hierarchy"]) if isinstance(distributed, Mapping) else ()
    vocab_split_axes = set()
    if isinstance(distributed, Mapping):
        policies = distributed.get("axis_policies", ())
        vocab_policy = policies[1] if len(policies) > 1 else {}
        if vocab_policy.get("kind") == "split":
            for stage in vocab_policy.get("stages", ()):
                vocab_split_axes.update(int(axis) for axis in stage.get("hierarchy_axes", ()))
    levels = (
        str(distributed.get("placement", {}).get("hierarchy_levels", ""))
        if isinstance(distributed, Mapping) else ""
    ) or "b" * len(hierarchy)
    if any(levels[axis] in {"c", "d"} for axis in vocab_split_axes):
        raise CodegenError(
            "Greedy distributed_argmax cannot reduce a logits split across "
            "device/node placement axes without a remote partial reduction."
        )
    partial_owner_index, partial_owner_count = _chip_local_owner_group(
        logits_abi, prod(hierarchy, start=1),
    )
    single_owner = raw["parameters"].get("single_owner", False)
    if single_owner and partial_owner_count != 1:
        raise CodegenError("Local argmax requires all logits in one CTA owner.")
    block_axes = tuple(axis for axis, level in enumerate(levels) if level not in {"c", "d"})
    owner_coordinates = tuple(
        f"((greedy_owners // {prod(hierarchy[inner] for inner in block_axes if inner > axis)}) % {extent})"
        if axis in block_axes else _mesh_coordinate(axis, len(hierarchy))
        for axis, extent in enumerate(hierarchy)
    )
    return {
        "single_owner": single_owner,
        "logits": _pointer(logits),
        "result": _pointer(result),
        "partial_max": _pointer(partial_max),
        "partial_index": _pointer(partial_index),
        "partial_owner_count": partial_owner_count,
        "partial_owner_index": partial_owner_index,
        "local_capacity": local_shape[-1],
        "batch_capacity": local_shape[0],
        "active": " & ".join(
            f"(({coordinate}) < ({emit_active_extent(logits_abi, axis)}))"
            for axis, coordinate in enumerate(coordinates)
        ),
        "logical_index": emit_logical_coordinate(logits_abi, 1, coordinates),
        "logits_offset": emit_local_scalar_offset(
            logits_abi, coordinates
        ),
        "partial_batch_logical": emit_logical_coordinate(
            logits_abi, 0, ("partial_batch", "0"), shard_coordinates=owner_coordinates or None,
        ),
        "result_capacity": output_domain["capacity"],
        "result_active": output_domain["active"],
        "result_logical_batch": output_domain["logical_coordinates"][0],
        "result_offset": emit_local_scalar_offset(result["abi"], output_domain["local_coordinates"]),
        "result_writer": _canonical_writer_active(result["abi"]),
        "vocab_size": _static_shape(logits_abi, "logical_shape")[-1],
        "tile": int(raw["parameters"]["vocab_tile"]),
    }
