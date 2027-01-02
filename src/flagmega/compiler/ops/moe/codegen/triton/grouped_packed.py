# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and bind FP32 projections over native packed expert banks."""

from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer
from flagmega.ir import DType
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.types.distributed_inference import tensor_of


def propose_grouped_packed(node, context, source, parameters):
    result = tensor_of(node.type)
    tokens, routes, width = result.shape
    k = source.shape[-1]
    if (
        tokens.value != 1 or not k.is_fixed
        or source.dtype != DType.FLOAT32 or result.dtype != DType.FLOAT32
        or parameters["scale_block"] is not None
        or effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic()
    ):
        return None
    family = "grouped_matmul"
    scheme = f"{parameters['encoding']}_fp32"
    native = tuple(impl for impl in context.implementations(family, node=node, kernel_scheme=scheme)
                   if k.fixed_value % impl.contract["k_alignment"] == 0)
    if not native:
        return None
    implementation = native[0]
    width_tiles = -(-width.fixed_value // implementation.parameters["tile_n"])
    tiles = routes.fixed_value * width_tiles
    tile_size = 1
    if implementation.contract.get("vector_core_work_distribution"):
        tile_size = -(-tiles // context.target.capability.vector_core_num)
    return propose_ragged(node, context, family, tokens * tiles, tile=tile_size, implementations=native,
                          semantic_parameters=parameters)


def bind_grouped_packed(parameters, source, weights, indices, result, routes, width, k):
    source_strides = source["abi"]["scalar_storage_strides"]
    output_strides = result["abi"]["scalar_storage_strides"]
    fold_min = parameters.get("lane_fold_k_min")
    refinements = {}
    if fold_min is not None:
        refinements = {
            "accumulate_lanes": fold_min <= k <= parameters["lane_fold_k_max"] and k % 256 == 0,
            "aligned_header": weights["abi"].get("alignment_bytes", 1) % 2 == 0,
        }
    if parameters.get("aligned_iq4_words"):
        refinements["aligned_words"] = weights["abi"].get("alignment_bytes", 1) % 4 == 0
    if parameters.get("planar_q4_0_layout") == "matrix":
        refinements["planar"] = True
    return {
        **refinements,
        "source_ptr": _pointer(source), "weights_ptr": _pointer(weights),
        "indices_ptr": _pointer(indices), "output_ptr": _pointer(result),
        "experts": parameters["experts"], "width": width, "k": k, "tile": parameters["tile_n"],
        "routes": routes, "tiles_per_program": parameters["task_mapping"]["tile_size"],
        "source_route_stride": source_strides[-2] if len(source_strides) == 3 else 0,
        "source_feature_stride": source_strides[-1],
        "indices_stride": indices["abi"]["scalar_storage_strides"][-1],
        "output_route_stride": output_strides[-2], "output_feature_stride": output_strides[-1],
    }
