# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical bindings for grouped causal dynamic convolution."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent


@register_builtin_family_encoder('dynamic_conv')
def dynamic_conv_call(raw):
    attrs = raw["semantic_attrs"]
    params = raw.get("parameters", {})
    value = _buffer(raw, "inputs", "value")
    dynamic_weights = _buffer(raw, "inputs", "dynamic_weights")
    base_kernel = _buffer(raw, "inputs", "base_kernel")
    result = _buffer(raw, "outputs", "result")
    hidden = int(value["abi"]["local_capacity_shape"][1])
    group_size = int(attrs["group_size"])
    kernel_size = int(attrs["kernel_size"])
    block = int(params.get("tile_channels", 128))
    return {
        "value": _pointer(value),
        "dynamic_weights": _pointer(dynamic_weights),
        "base_kernel": _pointer(base_kernel),
        "result": _pointer(result),
        "tokens": emit_active_extent(value["abi"], 0),
        "hidden": hidden,
        "group_size": group_size,
        "groups": hidden // group_size,
        "kernel_size": kernel_size,
        "side": int(attrs["side"]),
        "block": block,
        "tiles_c": -(-hidden // block),
        "dtype": _triton_dtype(value["abi"]["scalar_dtype"]),
    }
