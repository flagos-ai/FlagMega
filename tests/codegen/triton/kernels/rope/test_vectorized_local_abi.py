# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.abi.package.call_abi import describe_local_buffer_abi
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.kernel_call_renderers import prepare_kernel_calls
from flagmega.compiler import Compiler


def _descriptor(name, dtype, shape):
    nbytes = dtype.itemsize
    for extent in shape:
        nbytes *= extent
    physical = fm.PhysicalBuffer(f"physical:{name}", "workspace", fm.dim(nbytes), 16)
    strides = []
    stride = 1
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    return fm.BufferDescriptor(
        name,
        dtype,
        shape,
        tuple(reversed(strides)),
        "workspace",
        16,
        fm.MemSpan(physical),
    )


def _parameter(formal, descriptor):
    return {
        "formal":
        formal,
        "buffers": ({
            "formal": formal,
            "actual": descriptor.id,
            "runtime_argument": descriptor.id,
            "runtime_value_kind": "pointer",
            "abi": describe_local_buffer_abi(descriptor),
        }, ),
    }


def test_rope_renderer_scalarizes_input_and_double_lane_rotary_tables():
    value = _descriptor("value", fm.vector_type("bfloat16", (8, )), (1, 8, 2))
    table_type = fm.vector_type("float32", (2, 8))
    cos = _descriptor("cos", table_type, (1, 1, 1))
    sin = _descriptor("sin", table_type, (1, 1, 1))
    result = _descriptor("result", fm.vector_type("bfloat16", (8, )), (1, 8, 2))

    call = prepare_kernel_calls(({
        "call": "rope",
        "family": "rope",
        "variant": "decode",
        "execution_kind": "local_shard",
        "parameters": {"elements_per_program": 64},
        "semantic_attrs": {},
        "inputs": (
            _parameter("input", value),
            _parameter("cos", cos),
            _parameter("sin", sin),
        ),
        "outputs": (_parameter("result", result), ),
        "workspaces": (),
    }, ), function_name="main")[0]

    assert call["local_capacity"] == 128
    assert call["head_dim"] == 16
    assert "% 8" in call["dimension"]
    assert "% 8" in call["source_offset"]
    assert "% 8" in call["partner_offset"]
    assert "% 16" in call["cosine_offset"]
    assert "% 16" in call["sine_offset"]
    assert "% 8" in call["result_offset"]


def test_scalar_rope_keeps_the_same_renderer_path_without_lane_coordinates():
    value = _descriptor("value", fm.DType.BFLOAT16, (1, 8, 16))
    cos = _descriptor("cos", fm.DType.FLOAT32, (1, 1, 16))
    sin = _descriptor("sin", fm.DType.FLOAT32, (1, 1, 16))
    result = _descriptor("result", fm.DType.BFLOAT16, (1, 8, 16))

    call = prepare_kernel_calls(({
        "call": "rope",
        "family": "rope",
        "variant": "decode",
        "execution_kind": "local_shard",
        "parameters": {"elements_per_program": 64},
        "semantic_attrs": {},
        "inputs": (
            _parameter("input", value),
            _parameter("cos", cos),
            _parameter("sin", sin),
        ),
        "outputs": (_parameter("result", result), ),
        "workspaces": (),
    }, ), function_name="main")[0]

    assert call["local_capacity"] == 128
    assert call["head_dim"] == 16
    assert "% 8" not in call["dimension"]
    assert call["result_offset"]
