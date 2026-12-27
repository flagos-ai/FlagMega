# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation catalog and task geometry for SM120 tensor-core projections."""

from math import prod

from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir import DistributedType, DType, QuantizedTensorType, TensorLayout
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of


def mma_warps(bm, bn, warps):
    """Match FlagTree MMA v2's warp tiling for independent two-dimensional dots."""
    reps = [bm // 16, bn // 8]
    layout = [1, 1]
    while prod(layout) < warps:
        axis = int(reps[1] > reps[0])
        layout[axis] *= 2
        reps[axis] = max(1, reps[axis] // 2)
    return layout


def implementations():
    from flagmega.codegen.triton.implementation import TritonImplementation

    dense = TritonImplementation(
        "tir.dense_matmul.sm120_contiguous", "dense_matmul", "sm120_contiguous", {"tile_n": 64},
        {"input_kind": "contiguous", "epilogue": "none", "vectorization_kind": "scalar"},
        facts={"sm120_projection": True, "required_codegen_backend": "triton"},
    )
    return (dense,)


def _shape(value_type):
    return tuple(dim.fixed_value for dim in tensor_of(value_type).shape)


def contiguous_dense_parameters(node, module, *, hardware=None):
    if (node.op != "math.matmul" or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
            or node.attrs.get("round_product") or node.attrs.get("reduction_order", "relaxed") != "relaxed"):
        return None
    mesh = effective_execution_mesh(module, node)
    if mesh is None or mesh.fixed_size != 1:
        return None
    types = tuple(module.node_map[value].type for value in node.inputs) + (node.type,)
    for value_type in types:
        if isinstance(value_type, QuantizedTensorType):
            return None
        value = tensor_of(value_type)
        if (value.dtype != DType.BFLOAT16 or value.layout != TensorLayout()
                or not all(dim.is_fixed for dim in value.shape)):
            return None
        if isinstance(value_type, DistributedType) and not all_broadcast(value_type):
            return None
    m, n = _shape(node.type)
    _, k = _shape(types[0])
    if m < 1 or (m == 1 and n < 256) or n % 8 or k % 16:
        return None
    rule = lookup_schedule_rule(
        hardware or "nvidia-sm120",
        ScheduleProblem("matmul", m=m, n=n, k=k, dtype=DType.BFLOAT16),
        variant="sm120_contiguous",
    )
    if rule is not None:
        c = rule.candidate
        bm, bn, bk, warps = c.tile_m, c.tile_n, c.tile_k, c.num_warps
    else:
        bm, bn, bk, warps = (16 if m <= 16 else 32), 64, 32, 4
    return dict(tile_m=bm, tile_n=bn, tile_k=bk, num_warps=warps, mma_warps=mma_warps(bm, bn, warps))


def task_geometry(params, input_types):
    m, _ = _shape(input_types[0])
    n, _ = _shape(input_types[1])
    rows, columns = params["tile_m"], params["tile_n"]
    return -(-m // rows) * -(-n // columns), rows * columns
