# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scalar batched matmul with runtime reduction or feature extents."""

from math import prod

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.layout.local_domains import _scalar_local_domain
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffer,
    _pointer,
    _static_shape,
    _triton_dtype,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.ir import DType, TensorType, logical_type
from flagmega.ir.types.distributed_inference import all_broadcast

_TILE = 16


def propose_symbolic_matmul(node, context):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    operands = tuple(context.module.node_map[value].type for value in node.inputs)
    tensors = tuple(logical_type(value) for value in (*operands, node.type))
    if not all(isinstance(t, TensorType) and t.dtype in (DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16)
               for t in tensors):
        return None
    a, _, result = tensors
    dim_k = a.shape[-2 if node.attrs.get("transpose_a", False) else -1]
    if dim_k.is_fixed and result.shape[-1].is_fixed:
        return None
    if not all(all_broadcast(value) for value in (*operands, node.type)):
        return None
    if node.attrs.get("reduction_order") or node.attrs.get("mma_block_k"):
        return None
    capacity = prod(axis.maximum for axis in result.shape)
    return propose_ragged(
        node, context, "symbolic_matmul", capacity, tile=_TILE,
        semantic_parameters={"vector_schedule": configured_vector_schedule(
            vectorization_contract(node), lowering="output_tile", tile_n=_TILE,
        )},
    )


@register_builtin_family_encoder('symbolic_matmul', category='matmul')
def symbolic_matmul_call(raw):
    lhs = _buffer(raw, "inputs", "lhs")
    rhs = _buffer(raw, "inputs", "rhs")
    output = _buffer(raw, "outputs", "result")
    domain = _scalar_local_domain(output["abi"], "flat", bounded=True)
    *batch, row, col = domain["local_coordinates"]
    attrs = raw["semantic_attrs"]
    a_transpose, b_transpose = attrs["transpose_a"], attrs["transpose_b"]

    def input_offset(buffer, leading, matrix):
        shape = _static_shape(buffer["abi"], "local_capacity_shape")
        padding = len(leading) - (len(shape) - 2)
        coordinates = tuple(coord if size != 1 else "0"
                            for coord, size in zip(leading[padding:], shape[:-2], strict=True))
        return emit_local_scalar_offset(buffer["abi"], (*coordinates, *matrix))

    return {
        "source": _pointer(lhs), "weight": _pointer(rhs), "output": _pointer(output),
        "source_offset": input_offset(lhs, [f"({x})[:, None]" for x in batch],
                                      ("k[None, :]", f"({row})[:, None]") if a_transpose else
                                      (f"({row})[:, None]", "k[None, :]")),
        "weight_offset": input_offset(rhs, [f"({x})[:, None]" for x in batch],
                                      (f"({col})[:, None]", "k[None, :]") if b_transpose else
                                      ("k[None, :]", f"({col})[:, None]")),
        "output_offset": emit_local_scalar_offset(output["abi"], domain["local_coordinates"],
                                                 bounded_vars=domain.get("bounded_vars")),
        "active": domain["active"], "capacity": domain["capacity"], "tile": _TILE,
        "reduction": emit_active_extent(lhs["abi"], -2 if a_transpose else -1),
        "round_product": attrs.get("round_product", False), "dtype": _triton_dtype(lhs["abi"]["scalar_dtype"]),
    }
