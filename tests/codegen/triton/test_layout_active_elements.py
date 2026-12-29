# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for dynamic active_elements bounds in broadcast_to and concat."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from flagmega.compiler.core.codegen.triton.families.bindings.tensor import broadcast as _broadcast_mod
from flagmega.compiler.core.codegen.triton.families.bindings.tensor.broadcast import broadcast_to_call
from flagmega.compiler.core.codegen.triton.families.bindings.tensor.concat import concat_call
from flagmega.ir import Dimension, DType, TensorType

TEMPLATE_ROOT = Path(_broadcast_mod.__file__).resolve().parents[3]


def _dynamic_tensor_abi(
    *,
    max_tokens: int,
    width: int,
    dynamic_axis0: bool = True,
    dtype: DType = DType.BFLOAT16,
) -> dict[str, object]:
    dim0 = (
        Dimension.from_data({"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": max_tokens})
        if dynamic_axis0
        else Dimension.from_data({"kind": "fixed", "value": max_tokens})
    )
    t = TensorType(dtype, (dim0, Dimension.from_data({"kind": "fixed", "value": width})))
    active_shape_data = [
        dim0.to_data(),
        Dimension.from_data({"kind": "fixed", "value": width}).to_data(),
    ]
    return {
        "type": t.to_data(),
        "storage": "tensor",
        "scalar_dtype": dtype.value,
        "scalar_lane_count": 1,
        "scalar_lane_shape": [],
        "local_capacity_shape": [max_tokens, width],
        "logical_shape": [max_tokens, width],
        "logical_shape_data": active_shape_data,
        "active_shape_data": active_shape_data,
        "active_shape_expressions": ["dim_tokens" if dynamic_axis0 else str(max_tokens), str(width)],
        "logical_coordinate_expressions": ["local_coord_0", "local_coord_1"],
        "storage_coordinate_expressions": ["local_coord_0", "local_coord_1"],
        "local_storage_strides": [width, 1],
        "scalar_storage_strides": [width, 1],
        "owner_count": 1,
        "owner_axes": [],
        "coordinate_space": "local",
    }


def _render_template(template_rel: str, call: dict[str, object]) -> str:
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_ROOT)))
    tpl = env.get_template(template_rel)
    return tpl.render(
        render_calls=[{
            "symbol": "_test_kernel",
            "signature": "src_ptr, dst_ptr, dim_tokens",
            **call,
        }],
    )


def test_broadcast_to_bounds_loop_by_active_elements():
    src_abi = _dynamic_tensor_abi(max_tokens=16384, width=1)
    dst_abi = _dynamic_tensor_abi(max_tokens=16384, width=8192)
    raw = {
        "family": "broadcast_to",
        "variant": "portable",
        "semantic_op": "tensors.broadcast_to",
        "semantic_attrs": {
            "shape": [
                {"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": 16384},
                {"kind": "fixed", "value": 8192},
            ],
        },
        "parameters": {"elements_per_program": 128},
        "inputs": [{"formal": "value", "buffers": [{"abi": src_abi, "runtime_argument": "src_ptr", "runtime_value_kind": "pointer", "byte_offset": 0, "pool_scope_stride_bytes": 0}]}],
        "outputs": [{"formal": "result", "buffers": [{"abi": dst_abi, "runtime_argument": "dst_ptr", "runtime_value_kind": "pointer", "byte_offset": 0, "pool_scope_stride_bytes": 0}]}],
    }
    bound = broadcast_to_call(raw)
    assert bound["capacity"] == 16384 * 8192
    assert bound["active_elements"] == "(dim_tokens) * 8192"
    rendered = _render_template("kernels/tensor/broadcast_to/portable.py.jinja", {"family": "broadcast_to", **bound})
    assert "tl.range(0, (dim_tokens) * 8192, 128)" in rendered
    assert "134217728, 128" not in rendered


def test_concat_bounds_loop_by_active_elements():
    src_abi = _dynamic_tensor_abi(max_tokens=16384, width=2048)
    dst_abi = _dynamic_tensor_abi(max_tokens=16384, width=4096)
    raw = {
        "family": "concat",
        "variant": "portable",
        "semantic_op": "tensors.concat",
        "semantic_attrs": {"axis": 1},
        "parameters": {"elements_per_program": 128},
        "inputs": [
            {"formal": "v0", "buffers": [{"abi": src_abi, "runtime_argument": "src0_ptr", "runtime_value_kind": "pointer", "byte_offset": 0, "pool_scope_stride_bytes": 0}]},
            {"formal": "v1", "buffers": [{"abi": src_abi, "runtime_argument": "src1_ptr", "runtime_value_kind": "pointer", "byte_offset": 0, "pool_scope_stride_bytes": 0}]},
        ],
        "outputs": [{"formal": "result", "buffers": [{"abi": dst_abi, "runtime_argument": "dst_ptr", "runtime_value_kind": "pointer", "byte_offset": 0, "pool_scope_stride_bytes": 0}]}],
    }
    bound = concat_call(raw)
    assert len(bound["entries"]) == 2
    assert all(entry["active_elements"] == "(dim_tokens) * 2048" for entry in bound["entries"])
    rendered = _render_template("kernels/tensor/concat/portable.py.jinja", {"family": "concat", **bound})
    assert rendered.count("tl.range(0, (dim_tokens) * 2048, 128)") == 2
    assert "33554432, 128" not in rendered
