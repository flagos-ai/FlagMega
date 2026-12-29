# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind one-owner ragged kernels to bufferized scalar storage."""


from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)


def _input(raw, name, index=0):
    return _buffer(raw, "inputs", name, index)


def _output(raw, name="result"):
    return _buffer(raw, "outputs", name)


def _pointers(raw, names):
    return {name: _pointer(_input(raw, name)) for name in names}


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _dtype(buffer):
    return _triton_dtype(buffer["abi"]["scalar_dtype"])


def _gdn_state(raw, index):
    source = _input(raw, "state", index)
    outputs = next((parameter for parameter in raw["inputs"] if parameter["formal"] == "state_out"), {})
    target = _input(raw, "state_out", index) if outputs.get("buffers") else source
    return {
        "state": _pointer(source), "state_out": _pointer(target),
        "slots": _pointer(_input(raw, "state", 2)), "offsets": _pointer(_input(raw, "state", 3)),
        "slot_extent": _shape(source)[1],
    }


@register_builtin_family_encoder('ragged_gdn_convolution')
def ragged_gdn_convolution_call(raw):
    attrs = raw["semantic_attrs"]
    qkv = _input(raw, "qkv")
    channels = _shape(qkv)[1]
    history = attrs["conv_kernel_size"] - 1
    return {
        **_gdn_state(raw, 0), **_pointers(raw, ("qkv", "conv_weight")),
        "output": _pointer(_output(raw, "result_0")), "channels": channels, "history": history,
        "lanes": int(_input(raw, "state", 0)["abi"]["scalar_lane_count"]),
        "tile": 64, "tiles": (channels + 63) // 64, "dtype": _dtype(qkv),
        "round_products": attrs["round_products"], "round_before_activation": attrs["round_before_activation"],
        "current_first": attrs["accumulation_order"] == "current_first",
    }
