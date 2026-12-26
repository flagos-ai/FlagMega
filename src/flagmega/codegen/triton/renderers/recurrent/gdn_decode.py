# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton gdn decode."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.grouped_coordinates import tiles_stay_within_groups
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _active_prefix_size,
    _buffer,
    _pointer,
    _static_shape,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import (
    _gdn_sm120_views,
    _gdn_state_pointer,
    _gdn_updates,
    _has_corex_gdn_tiles,
)
from flagmega.codegen.triton.renderers.recurrent.gdn_state_views import (
    _bind_contiguous_gdn_state,
    _bind_gdn_head_cta,
    _bind_gdn_whole_head_sm90,
    _corex_recurrent_tiles,
)
from flagmega.errors import CodegenError
from flagmega.ir import type_from_data
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements


def _gdn_recurrent_call(raw) -> dict[str, object]:
    if raw["variant"] in ("sm120_chunked_wy", "sm120_token_scan"):
        return _gdn_prefill_call(raw)
    return _gdn_recurrent_decode_call(raw)


def _gdn_prefill_call(raw):
    inputs = {name: _buffer(raw, "inputs", formal) for name, formal in (
        ("qkv", "qkv"), ("z", "z"), ("beta", "b_weight"), ("decay", "a_weight"),
        ("a_log", "a_log"), ("dt_bias", "dt_bias"), ("norm", "norm_weight"),
    )}
    inputs["state"] = _buffer(raw, "inputs", "state", 1)
    if raw["parameters"].get("transactional_verify"):
        inputs.update((name, _buffer(raw, "inputs", "state", part)) for part, name in
                      enumerate(("verify_trace_k", "verify_trace_delta", "verify_trace_decay"), 3))
    variant = raw["variant"]
    if variant == "sm120_chunked_wy":
        inputs["core"] = _buffer(raw, "workspaces", "core_scratch")
        inputs["wy"] = _buffer(raw, "workspaces", "wy_scratch")
        if raw["parameters"].get("wy_shared_qk"):
            inputs["wy_qk"] = _buffer(raw, "workspaces", "wy_qk")
    q8_index = raw["parameters"].get("verify_q8_output")
    output = _buffer(raw, "outputs", "result_0")
    q8 = {}
    if q8_index is not None:
        from flagmega.codegen.triton.renderers.common import verify_q8_planes

        q8 = verify_q8_planes(_buffer(raw, "outputs", f"result_{q8_index}"), 4096)
    if q8_index != 0:
        inputs["result"] = output
    attrs = raw["semantic_attrs"]
    return {
        "result": "None", "result_strides": (4096, 1), **q8,
        **{name: _pointer(binding) for name, binding in inputs.items()},
        **{f"{name}_strides": binding["abi"]["scalar_storage_strides"] for name, binding in inputs.items()},
        "tokens": emit_active_extent(output["abi"], 0),
        **({"trace_tokens": inputs["verify_trace_decay"]["abi"]["local_capacity_shape"][-2]}
           if "verify_trace_decay" in inputs else {}),
        "value_tile": raw["parameters"]["tile_state"][1],
        "epsilon": repr(float(attrs["epsilon"])),
        "qk_epsilon": repr(float(attrs["qk_norm_epsilon"])),
        "round_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
    }


def _gdn_sequence_call(raw, **views) -> dict[str, object]:
    """A prefill chunk on one owner: every [token, channel] view is dense and row-major."""
    attrs = raw.get("semantic_attrs", {})
    result = views["result"]
    shape = _static_shape(result["abi"], "local_capacity_shape")
    tokens, values = shape[0], shape[-1]

    def rows(name):
        view = views[name]
        logical = _static_shape(view["abi"], "logical_shape")
        if (_static_shape(view["abi"], "local_capacity_shape") != logical or len(logical) != 2
                or logical[0] != tokens or tuple(view["abi"]["scalar_storage_strides"]) != (logical[1], 1)):
            raise CodegenError(f"Sequence GDN requires a dense [tokens, channels] {name} on one owner.")
        return logical[1]

    if (len(shape) != 2 or result["abi"]["scalar_dtype"] != "float32"
            or values != int(attrs["num_value_heads"]) * int(attrs["value_head_dim"])
            or attrs.get("b_weight_encoding") is not None or attrs.get("a_weight_encoding") is not None
            or not attrs.get("preprojected_gates") or attrs.get("deferred_updates")):
        raise CodegenError("Sequence GDN requires FP32 results of every value head, projected gates "
                           "and no deferred updates.")
    warps = int(raw["parameters"]["num_warps"])
    if warps != 4 or int(attrs["value_head_dim"]) != 128 or int(attrs["key_head_dim"]) != 128:
        raise CodegenError("Sequence GDN keeps one of 128 value rows of 128 keys per lane.")
    return {
        **{name: _pointer(view) for name, view in views.items()},
        "b_stride": rows("b_weight"), "a_stride": rows("a_weight"),
        "tokens": tokens, "sequence_warps": warps,
        "qkv_stride": rows("qkv"), "z_stride": rows("z"), "result_stride": rows("result"),
        "projection_stride": rows("projection_input"),
        "projection_dim": _static_shape(views["projection_input"]["abi"], "logical_shape")[-1],
        "value_heads": int(attrs["num_value_heads"]), "key_heads": int(attrs["num_key_heads"]),
        "key_dim": int(attrs["key_head_dim"]), "value_dim": int(attrs["value_head_dim"]),
        "repeats": int(attrs["num_value_heads"]) // int(attrs["num_key_heads"]),
        "epsilon": repr(float(attrs["epsilon"])),
        "query_scale": repr(1.0 / (int(attrs["key_head_dim"])**0.5)),
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "output_gate": attrs.get("output_gate", "silu"),
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
        "cpp_task_mapping": "independent-cta",
    }


def _gdn_sm120_split_call(raw, state, result) -> dict[str, object]:
    scratch = _buffer(raw, "workspaces", "core_scratch")
    from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120 import gdn as contract
    from flagmega.ir import DType
    views = {name: (_buffer(raw, "inputs", name), spec)
             for name, spec in contract.RECURRENT_INPUTS.items()}
    views.update(state=(state, contract.STATE), result=(result, contract.Z),
                 core_scratch=(scratch, (DType.FLOAT32, (48, 128))))
    for name, size in (("normalized_qkv", 10240), ("beta", 48), ("gate", 48)):
        views[name] = (_buffer(raw, "workspaces", name), (DType.FLOAT32, (size,)))
    attrs = raw["semantic_attrs"]
    key_tile, value_tile = raw["parameters"]["tile_state"]
    if (key_tile != 128 or value_tile not in (8, 16)
            or not contract.matches_recurrent_attrs(attrs)):
        raise CodegenError("Invalid SM120 split-V GDN arithmetic or tile contract.")
    return {
        **_gdn_sm120_views(raw, views),
        "value_tile": value_tile,
        "epsilon": repr(float(attrs["epsilon"])),
        "qk_norm_add": attrs.get("qk_norm_mode", "clamp") == "add",
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "round_normalized_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "sigmoid_only": attrs.get("output_gate", "silu") == "sigmoid",
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
    }


def _gdn_recurrent_decode_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.candidates.recurrent import gdn_head_cta

    state = _buffer(raw, "inputs", "state", 1)
    qkv = _buffer(raw, "inputs", "qkv")
    z = _buffer(raw, "inputs", "z")
    projection_input = _buffer(raw, "inputs", "projection_input")
    b_weight = _buffer(raw, "inputs", "b_weight")
    a_weight = _buffer(raw, "inputs", "a_weight")
    a_log = _buffer(raw, "inputs", "a_log")
    dt_bias = _buffer(raw, "inputs", "dt_bias")
    norm_weight = _buffer(raw, "inputs", "norm_weight")
    result = _buffer(raw, "outputs", "result_0")
    if raw["variant"] == "sm120_v4_split":
        return _gdn_sm120_split_call(raw, state, result)
    if raw["variant"] == "sequence":
        return _gdn_sequence_call(raw, state=state, qkv=qkv, z=z, projection_input=projection_input,
                                  b_weight=b_weight, a_weight=a_weight, a_log=a_log, dt_bias=dt_bias,
                                  norm_weight=norm_weight, result=result)
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    local_value = "local_values"
    # A bucketed call owns one owner-local row per token and must replay
    # decode-1's recurrence sequentially: token r's state update is token r+1's
    # input. Rows are therefore a kernel loop, never a wider reduction, and the
    # per-row qkv/z/result/projection addresses follow the row loop coordinate.
    local_m = prod(local_shape[:-1], start=1)
    if local_m != 1 and raw.get("variant") not in ("persistent", "contiguous"):
        raise CodegenError(
            f"TIR GDN recurrent {raw.get('variant')!r} variant requires exactly "
            f"one owner-local row; got {local_m}."
        )
    # Only the persistent single-sequence scan has dynamic token addressing
    # and a synchronization point between consecutive scratch reuses.
    scan = (raw.get("corex_dynamic") and raw["variant"] == "persistent"
            and len(local_shape) == 2 and local_m > 1
            and _static_shape(result_abi, "logical_shape")[0] == local_m
            and local_m <= 2048)
    # The structured CoreX launch binds decode's one row as a runtime scalar.
    decode_scan = local_m == 1 and _has_corex_gdn_tiles(raw, "gdn_recurrent")
    active_rows = _active_prefix_size(result_abi, 1) if scan else "dim_tokens" if decode_scan else local_m
    row_coordinate = "recurrent_token" if local_m != 1 or decode_scan else None
    rows = (
        tuple("0" for _ in local_shape[:-1]) if row_coordinate is None
        else _unflattened_coordinates(local_shape[:-1], row_coordinate)
    )
    qkv_base = _pointer(qkv)
    projection_base = _pointer(projection_input)
    if row_coordinate is not None:
        qkv_base = f"({qkv_base} + ({emit_local_scalar_offset(qkv['abi'], (*rows, '0'))}))"
        projection_base = (
            f"({projection_base} + "
            f"({emit_local_scalar_offset(projection_input['abi'], (*rows, '0'))}))"
        )
    global_value = emit_logical_coordinate(result_abi, 1, ("0", local_value))
    attrs = raw.get("semantic_attrs", {})
    b_encoding = attrs.get("b_weight_encoding")
    a_encoding = attrs.get("a_weight_encoding")
    preprojected_gates = attrs.get("preprojected_gates", False)
    for encoding in (b_encoding, a_encoding):
        if encoding is not None and encoding not in (
                BLOCK_BYTES if raw.get("platform") in {"cpu", "hexagon"} else {"IQ4_XS", "Q4_0", "Q4_K", "Q8_0"}):
            raise CodegenError(f"Unsupported native GGUF recurrent encoding {encoding!r}.")
    distributed_data = result_abi.get("distributed_type")
    uniform_projection_rows = distributed_data is not None and tiles_stay_within_groups(
        type_from_data(distributed_data),
        1,
        int(raw["parameters"]["tile_state"][1]),
        int(attrs["value_head_dim"]),
    )
    if raw.get("platform") == "ascend" and local_shape[-1] == attrs["num_value_heads"] * attrs["value_head_dim"]:
        uniform_projection_rows = (
            int(attrs["value_head_dim"]) % int(raw["parameters"]["tile_state"][1]) == 0
            and (uniform_projection_rows or (
                result_abi.get("owner_count", 1) == 1
                and local_shape == _static_shape(result_abi, "logical_shape")
            ))
        )
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_DIRECT32,
        SM90_PHASED_IMPLEMENTATIONS,
        SM90_PHASED_SCRATCH,
        SM90_WHOLE_HEAD_IMPLEMENTATIONS,
    )

    variant = raw.get("variant")
    implementation = next((impl for impl in SM90_WHOLE_HEAD_IMPLEMENTATIONS if impl.variant == variant), None)
    if implementation is not None:
        views = {
            "recurrent": state, "qkv": qkv, "z": z, "projection_input": projection_input,
            "b_weight": b_weight, "a_weight": a_weight, "a_log": a_log, "dt_bias": dt_bias,
            "norm_weight": norm_weight, "result": result,
        }
        if implementation in SM90_PHASED_IMPLEMENTATIONS:
            views.update({name: _buffer(raw, "workspaces", name) for name in SM90_PHASED_SCRATCH})
        elif implementation is not SM90_DIRECT32:
            views.update({name: _buffer(raw, "workspaces", name)
                          for name in ("core_scratch", "partial_ss", "head_arrival_counter")})
        return _bind_gdn_whole_head_sm90(raw, views, implementation)
    contiguous = variant == "contiguous"
    scratch = None if contiguous else _buffer(raw, "workspaces", "core_scratch")
    result_context = {
        "state": _gdn_state_pointer(raw, state),
        **_gdn_updates(raw),
        "qkv": qkv_base,
        "qkv_raw": _pointer(qkv),
        "z": _pointer(z),
        "projection_input": projection_base,
        "projection_raw": _pointer(projection_input),
        "b_weight": _pointer(b_weight),
        "a_weight": _pointer(a_weight),
        **({
            "b_gate_offset": emit_local_scalar_offset(b_weight["abi"], (*rows, "value_heads")),
            "a_gate_offset": emit_local_scalar_offset(a_weight["abi"], (*rows, "value_heads")),
        } if preprojected_gates else {}),
        "a_log": _pointer(a_log),
        "dt_bias": _pointer(dt_bias),
        "norm_weight": _pointer(norm_weight),
        "result": _pointer(result),
        "core_scratch": "None" if contiguous else _pointer(scratch),
        "local_m": local_m,
        **({"active_rows": active_rows} if scan or decode_scan else {}),
        "z_offset": emit_local_scalar_offset(z["abi"], (*rows, local_value)),
        "result_offset": emit_local_scalar_offset(result_abi, (*rows, local_value)),
        # cpu_worker token rows: the template walks a prefill chunk token after token (gdn_token) from the
        # unoffset buffers, so the state carries from one token to the next.
        "rows": local_shape[0],
        "qkv_buffer": _pointer(qkv),
        "projection_buffer": _pointer(projection_input),
        "qkv_row": emit_local_scalar_offset(qkv["abi"], ("gdn_token", "0")),
        "projection_row": emit_local_scalar_offset(projection_input["abi"], ("gdn_token", "0")),
        "token_z_offset": emit_local_scalar_offset(z["abi"], ("gdn_token", local_value)),
        "token_result_offset": emit_local_scalar_offset(result_abi, ("gdn_token", local_value)),
        "local_capacity": local_shape[-1],
        "active_values": emit_active_extent(result_abi, 1),
        "global_value": global_value,
        "global_projection_value": emit_logical_coordinate(result_abi, 1, ("0", "recurrent_start")),
        "value_heads": int(attrs["num_value_heads"]),
        "key_heads": int(attrs["num_key_heads"]),
        "key_dim": int(attrs["key_head_dim"]),
        "value_dim": int(attrs["value_head_dim"]),
        "projection_dim": _static_shape(projection_input["abi"], "logical_shape")[-1],
        "repeats": int(attrs["num_value_heads"]) // int(attrs["num_key_heads"]),
        "epsilon": repr(float(attrs["epsilon"])),
        "value_tile": int(raw["parameters"]["tile_state"][1]),
        "head_block": int(raw["parameters"]["tile_state"][0]),
        "projection_tile": int(raw["parameters"]["projection_tile"]),
        "uniform_projection_rows": uniform_projection_rows,
        "complete_local_head": local_shape[-1] == int(attrs["value_head_dim"]) and distributed_data is not None
        and tiles_stay_within_groups(type_from_data(distributed_data), 1,
                                    int(attrs["value_head_dim"]), int(attrs["value_head_dim"])),
        "query_scale": repr(1.0 / (int(attrs["key_head_dim"])**0.5)),
        "qk_norm_add": attrs.get("qk_norm_mode", "clamp") == "add",
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "round_normalized_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "gate_math_mode": attrs.get("gate_math_mode", "accurate"),
        "accurate_norm_silu": attrs.get("norm_math_mode", "fast") == "accurate",
        "output_gate": attrs.get("output_gate", "silu"),
        "writer_active": _distributed_unique_writer_active(result_abi),
        "b_weight_encoding": b_encoding,
        "a_weight_encoding": a_encoding,
        "packed_projection_q8_1": bool(attrs.get("packed_projection_q8_1", False)),
        "projection_activation_quantization": attrs.get("projection_activation_quantization"),
        **{f"{name}_weight_row_bytes": (
            _static_shape(projection_input["abi"], "logical_shape")[-1] // block_elements(encoding)
            * BLOCK_BYTES[encoding]) for name, encoding in (("b", b_encoding), ("a", a_encoding))
           if encoding is not None},
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
        "tokens": local_m,
    }
    result_context.update(_corex_recurrent_tiles(raw, result, scratch, result_context))
    if local_m > 1 and raw.get("platform") == "hexagon":
        # A prefill chunk: the recurrence runs token by token (gdn_token), each
        # token's rows located through the same local ABIs.
        token = ("gdn_token", "0")
        result_context.update({
            "qkv_token_offset": emit_local_scalar_offset(qkv["abi"], token),
            "projection_token_offset": emit_local_scalar_offset(projection_input["abi"], token),
            "result_token_offset": emit_local_scalar_offset(result_abi, token),
        })
    if contiguous:
        _bind_contiguous_gdn_state(raw, result_abi, local_shape, result_context, b_encoding, a_encoding, local_m)
    if raw.get("implementation") == gdn_head_cta.SM120_IMPLEMENTATION.id:
        inputs = dict(zip(gdn_head_cta.INPUT_VIEWS,
                          (qkv, z, projection_input, b_weight, a_weight, a_log, dt_bias, norm_weight), strict=True))
        result_context.update(_bind_gdn_head_cta(raw, result_context, {
            "recurrent": state, **inputs, "result": result, "core_scratch": scratch,
        }))
    if raw.get("implementation") == "tir.gdn_recurrent.persistent_scalar_head_gates_v1":
        from flagmega.codegen.gdn_head_gates import prepare_fields
        result_context.update(prepare_fields(raw, result_context))
        result_context["head_gate_first_value"] = emit_logical_coordinate(result_abi, 1, ("0", "0"))
    if raw.get("variant") == "state_smem_pipeline":
        from flagmega.ir.tir import tir_from_data
        partition = raw["transfer_pipeline"]["channels"][0].get("inplace_partition")
        partition = None if partition is None else tir_from_data(partition)
        if (partition is None or partition.source_field_path != ("recurrent", ) or partition.source_row_rank != 3
                or partition.output_index != 0 or partition.output_axis != 1
                or partition.tile_rows != result_context["value_tile"]):
            raise CodegenError("GDN state pipeline requires the verified recurrent row partition.")
        result_context.update({
            name: raw["parameters"][name]
            for name in ("num_stages", "producer_warps", "producer_registers", "consumer_warps")
        })
    return result_context
