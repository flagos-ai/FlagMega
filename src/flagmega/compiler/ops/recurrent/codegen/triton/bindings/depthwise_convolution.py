# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical bindings for rectangular convolution histories."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.ir import RefType, type_from_data


@register_builtin_family_encoder('depthwise_state_convolution')
def depthwise_state_convolution_call(raw):
    attrs = raw["semantic_attrs"]
    qkv = _buffer(raw, "inputs", "qkv")
    weight = _buffer(raw, "inputs", "conv_weight")
    history = _buffer(raw, "inputs", "state")
    output = _buffer(raw, "outputs", "result_0")
    state_type = next(item.get("type") for item in raw["inputs"] if item["formal"] == "state")
    reference = state_type is not None and isinstance(type_from_data(state_type), RefType)
    updated = history if reference else _buffer(raw, "outputs", "result_1")
    strides = history["abi"]["scalar_storage_strides"][-2:]
    out_strides = updated["abi"]["scalar_storage_strides"][-2:]
    kernel, dilation = attrs["conv_kernel_size"], attrs.get("dilation", 1)
    return {
        "source": _pointer(qkv), "weight": _pointer(weight), "history": _pointer(history),
        "result": _pointer(output), "updated": _pointer(updated), "reference": reference,
        "tokens": emit_active_extent(output["abi"], 0), "channels": output["abi"]["local_capacity_shape"][1],
        "history_size": (kernel - 1) * dilation, "kernel": kernel, "dilation": dilation,
        "history_strides": strides[::-1] if reference else strides,
        "updated_strides": out_strides[::-1] if reference else out_strides,
        "source_strides": qkv["abi"]["scalar_storage_strides"],
        "weight_strides": weight["abi"]["scalar_storage_strides"],
        "result_strides": output["abi"]["scalar_storage_strides"],
        "dtype": _triton_dtype(qkv["abi"]["scalar_dtype"]),
        "round_products": attrs["round_products"], "round_before_activation": attrs["round_before_activation"],
        "current_first": attrs["accumulation_order"] == "current_first",
        "transactional_verify": bool(raw.get("parameters", {}).get("transactional_verify")),
    }
