# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gdn call rendering for bufferized Triton."""

from __future__ import annotations

from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import _active_prefix_size, _buffer, _pointer, _static_shape, _tensor_type
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _corex_gdn_tiles as _corex_gdn_tiles
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _gdn_sm120_views as _gdn_sm120_views
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _gdn_state_pointer as _gdn_state_pointer
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _gdn_updates as _gdn_updates
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _has_corex_gdn_tiles as _has_corex_gdn_tiles
from flagmega.codegen.triton.renderers.recurrent.gdn_bindings import _token_state_pointers as _token_state_pointers
from flagmega.codegen.triton.renderers.recurrent.gdn_decode import _gdn_prefill_call as _gdn_prefill_call
from flagmega.codegen.triton.renderers.recurrent.gdn_decode import _gdn_recurrent_call as _gdn_recurrent_call
from flagmega.codegen.triton.renderers.recurrent.gdn_decode import (
    _gdn_recurrent_decode_call as _gdn_recurrent_decode_call,
)
from flagmega.codegen.triton.renderers.recurrent.gdn_decode import _gdn_sequence_call as _gdn_sequence_call
from flagmega.codegen.triton.renderers.recurrent.gdn_decode import _gdn_sm120_split_call as _gdn_sm120_split_call
from flagmega.codegen.triton.renderers.recurrent.gdn_q8 import _gdn_fused_q8_call as _gdn_fused_q8_call
from flagmega.codegen.triton.renderers.recurrent.gdn_state_views import (
    _bind_contiguous_gdn_state as _bind_contiguous_gdn_state,
)
from flagmega.codegen.triton.renderers.recurrent.gdn_state_views import _bind_gdn_head_cta as _bind_gdn_head_cta
from flagmega.codegen.triton.renderers.recurrent.gdn_state_views import (
    _bind_gdn_whole_head_sm90 as _bind_gdn_whole_head_sm90,
)
from flagmega.codegen.triton.renderers.recurrent.gdn_state_views import _corex_recurrent_tiles as _corex_recurrent_tiles
from flagmega.codegen.triton.renderers.recurrent.gdn_state_views import _gdn_view_alignment as _gdn_view_alignment
from flagmega.errors import CodegenError
from flagmega.ir import DType


def _gdn_convolution_call(raw) -> dict[str, object]:
    qkv = _buffer(raw, "inputs", "qkv")
    state = _buffer(raw, "inputs", "state", 0)
    weight = _buffer(raw, "inputs", "conv_weight")
    result = _buffer(raw, "outputs", "result_0")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 2:
        raise CodegenError("TIR GDN convolution requires a rank-two local output.")
    local_channel = "local_channels"
    global_channel = emit_logical_coordinate(
        result_abi, 1, ("0", local_channel)
    )
    attrs = raw.get("semantic_attrs", {})
    kernel = int(attrs["conv_kernel_size"])
    if raw["variant"] == "sm120_prefill":
        trace = {}
        if raw["parameters"].get("transactional_verify"):
            binding = _buffer(raw, "inputs", "state", 2)
            trace["verify_conv_trace"] = _pointer(binding)
            trace["trace_tokens"] = binding["abi"]["local_capacity_shape"][-2]
        if raw["parameters"].get("conv_inplace"):
            trace["conv_inplace"] = True
        if rows := raw["parameters"].get("conv_parallel_rows"):
            trace.update(conv_parallel_rows=rows, channel_tiles=local_shape[1] // raw["parameters"]["tile_channels"])
        return {
            **trace,
            "qkv": _pointer(qkv), "state": _pointer(state), "weight": _pointer(weight),
            "result": _pointer(result), "tokens": emit_active_extent(result_abi, 0),
            "source_strides": qkv["abi"]["scalar_storage_strides"],
            "result_strides": result_abi["scalar_storage_strides"],
            "weight_strides": weight["abi"]["scalar_storage_strides"],
            "history_stride": state["abi"]["scalar_storage_strides"][-1],
            "tile": int(raw["parameters"]["tile_channels"]),
            "round_products": bool(attrs.get("round_products", True)),
            "round_before_activation": bool(attrs.get("round_before_activation", True)),
            "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        }
    if raw["variant"] == "sm120_conv_l2":
        from flagmega.codegen.triton.candidates.recurrent.platforms.nvidia.sm120 import gdn as contract
        weight_shape = _static_shape(weight["abi"], "logical_shape")
        weight_spec = next((spec for spec in contract.CONV_WEIGHTS if spec[1] == weight_shape), None)
        if kernel != 4 or weight_spec is None:
            raise CodegenError("SM120 GDN convolution requires four weights per channel.")
        return {
            **_gdn_sm120_views(raw, {
                "qkv": (qkv, contract.QKV), "state": (state, contract.HISTORY),
                "weight": (weight, weight_spec), "result": (result, contract.QKV),
            }),
            "round_products": bool(attrs.get("round_products", True)),
            "round_before_activation": bool(attrs.get("round_before_activation", True)),
            "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        }
    corex = {}
    if _has_corex_gdn_tiles(raw, "gdn_convolution"):
        tokens = _tensor_type(result_abi).tensor.shape[0]
        if int(raw["parameters"]["tile_channels"]) != 128:
            raise CodegenError("CoreX GDN convolution requires 128 channels per CTA.")
        corex = _corex_gdn_tiles(raw, "gdn_convolution", result, {
            "qkv": (qkv, (DType.BFLOAT16, (tokens, 8192))),
            "result": (result, (DType.BFLOAT16, (tokens, 8192))),
            "weight": (weight, (DType.BFLOAT16, (8192, 1, 4))),
        }, {"convolution", "result"})
    tiles = {}
    if raw["variant"] == "prefill_tiles":
        shape, warps = _static_shape(result_abi, "logical_shape"), int(raw["parameters"]["warps_per_cta"])
        tile_stride = int(raw["parameters"]["tile_channels"]) * warps
        if local_shape != shape or _token_state_pointers(raw, 0) or shape[0] < kernel or shape[1] % tile_stride != 0:
            raise CodegenError(
                "Prefill GDN convolution tiles need whole [tokens, channels] values with channels divisible by "
                f"{tile_stride}, tokens >= {kernel}, and no token states."
            )
        tiles = {"cpp_task_mapping": "independent-cta", "tile_tokens": int(raw["parameters"]["tile_tokens"]),
                 "channel_blocks": shape[1] // tile_stride, "total_channels": shape[1]}
    return {
        **corex,
        **tiles,
        "qkv": _pointer(qkv),
        "state": _gdn_state_pointer(raw, state),
        "token_states": _token_state_pointers(raw, 0),
        "weight": _pointer(weight),
        "result": _pointer(result),
        # Logical channel ownership and physical storage are independent:
        # inputs/weights may be owner-local while the result is a canonical
        # shared tensor (or vice versa). Resolve each operand's own ABI.
        "source_offset": emit_local_scalar_offset(qkv["abi"], ("token_index", local_channel)),
        "result_offset": emit_local_scalar_offset(result_abi, ("token_index", local_channel)),
        "weight_offset": emit_local_scalar_offset(
            weight["abi"], (local_channel, *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "source_base_offset": emit_local_scalar_offset(qkv["abi"], ("token_index", "channel_start")),
        "result_base_offset": emit_local_scalar_offset(result_abi, ("token_index", "channel_start")),
        "weight_base_offset": emit_local_scalar_offset(
            weight["abi"], ("channel_start", *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "source_channel_stride": int(qkv["abi"]["scalar_storage_strides"][1]),
        "result_channel_stride": int(result_abi["scalar_storage_strides"][1]),
        "weight_channel_stride": int(weight["abi"]["scalar_storage_strides"][0]),
        "global_channel_origin": emit_logical_coordinate(result_abi, 1, ("0", "0")),
        "weight_kernel_stride": int(weight["abi"]["scalar_storage_strides"][-1]),
        "round_products": bool(attrs.get("round_products", True)),
        "round_before_activation": bool(attrs.get("round_before_activation", True)),
        "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        "tokens": _active_prefix_size(result_abi, 1) if raw.get("corex_dynamic") else local_shape[0],
        "local_capacity": local_shape[-1],
        "active_channels": emit_active_extent(result_abi, 1),
        "global_channel": global_channel,
        "history": kernel - 1,
        "kernel": kernel,
        "tile": int(raw["parameters"]["tile_channels"]),
        # Mutable state is shared across broadcast replicas.  Elect one
        # representative for every distinct result shard so replicas do not
        # apply the recurrence repeatedly to the same state coordinates.
        "writer_active": _distributed_unique_writer_active(result_abi),
    }
