# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Implementation catalog and task geometry for SM120 tensor-core projections."""

from math import prod

from flagmega.codegen.triton.families.static_tensor import NVFP4_FAMILIES, _ceil
from flagmega.dialects.quantized.nvfp4.ops.layout import SM120_PROJECTION_TILES, nvfp4_tile_bucket
from flagmega.dialects.quantized.nvfp4.ops.ops import AMAX_TILE
from flagmega.ir import DistributedType, DType, TensorLayout
from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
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

    quantized = tuple(TritonImplementation(
        f"tir.{family}.sm120_mma", family, "sm120_mma", {}, {"indexing": "local"},
        facts={"compact_tensor_tasks": True, "sm120_projection": True, "required_codegen_backend": "triton"},
    ) for family in NVFP4_FAMILIES)
    dense = TritonImplementation(
        "tir.dense_matmul.sm120_contiguous", "dense_matmul", "sm120_contiguous", {"tile_n": 64},
        {"input_kind": "contiguous", "epilogue": "none", "vectorization_kind": "scalar"},
        facts={"sm120_projection": True, "required_codegen_backend": "triton"},
    )
    return (*quantized, dense)


def _shape(value_type):
    return tuple(dim.fixed_value for dim in tensor_of(value_type).shape)


def contiguous_dense_parameters(node, module):
    if (node.op != "math.matmul" or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
            or node.attrs.get("round_product") or node.attrs.get("reduction_order", "relaxed") != "relaxed"):
        return None
    mesh = effective_execution_mesh(module, node)
    if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
        return None
    types = tuple(module.node_map[value].type for value in node.inputs) + (node.type,)
    for value_type in types:
        value = tensor_of(value_type)
        if (value.dtype != DType.BFLOAT16 or value.layout != TensorLayout()
                or not all(dim.is_fixed for dim in value.shape)):
            return None
        if isinstance(value_type, DistributedType) and not all_broadcast(value_type):
            return None
    m, n = _shape(node.type)
    _, k = _shape(types[0])
    if m <= 1 or n % 8 or k % 16:
        return None
    bm, bn, bk = (16 if m <= 16 else 32), 64, 32
    return dict(tile_m=bm, tile_n=bn, tile_k=bk, num_warps=4, mma_warps=mma_warps(bm, bn, 4))


def candidate_parameters(family, node, module):

    if family == "nvfp4_amax_partials":
        return {"num_warps": 4}
    if family == "nvfp4_quantize_activation":
        return dict(SM120_PROJECTION_TILES["quantize"])
    m, n = _shape(node.type)
    _, width = _shape(module.node_map[node.inputs[0]].type)
    bucket = nvfp4_tile_bucket(m, n, width * 2)
    bm, bn, bk, warps, stages, group_m = SM120_PROJECTION_TILES[bucket]
    return dict(tile_m=bm, tile_n=bn, tile_k=bk, num_warps=warps, stages=stages,
                group_m=group_m, mma_warps=mma_warps(bm, bn, warps))


def _quantize_geometry(groups, params):
    num_tiles = _ceil(groups, params["groups_per_cta"])
    max_ctas = params.get("max_ctas")
    tasks = min(num_tiles, max_ctas) if max_ctas else num_tiles
    return tasks, _ceil(groups, tasks) * 16


def task_geometry(family, params, input_types):
    shape = _shape(input_types[0])
    if family == "nvfp4_amax_partials":
        return params["partials"], AMAX_TILE
    if family == "nvfp4_quantize_activation":
        groups = prod(shape) // 16
        return _quantize_geometry(groups, params)
    bm, bn = params["tile_m"], params["tile_n"]
    w = input_types[3 if family == "nvfp4_dot_scaled_matmul" else 1]
    return _ceil(shape[0], bm) * _ceil(_shape(w)[0], bn), bm * bn
