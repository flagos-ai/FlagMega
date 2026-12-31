# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and bind an unquantized FP32 projection over native IQ4_XS expert banks."""

from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer
from flagmega.ir import DType
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.types.distributed_inference import tensor_of


def propose_grouped_iq4_xs(node, context, source, parameters):
    result = tensor_of(node.type)
    tokens, routes, width = result.shape
    k = source.shape[-1]
    if (
        tokens.value != 1 or not k.is_fixed or k.fixed_value % 256
        or source.dtype != DType.FLOAT32 or result.dtype != DType.FLOAT32
        or parameters["encoding"] != "iq4_xs" or parameters["scale_block"] is not None
        or effective_execution_mesh(context.module, node) != ExecutionMesh.dynamic()
    ):
        return None
    family = "grouped_matmul"
    native = context.implementations(family, node=node, kernel_scheme="iq4_xs_fp32")
    if not native:
        return None
    tile = native[0].parameters["tile_n"]
    work = tokens * routes.fixed_value * -(-width.fixed_value // tile)
    return propose_ragged(node, context, family, work, implementations=native, semantic_parameters=parameters)


def bind_grouped_iq4_xs(parameters, source, weights, indices, result, width, k):
    source_strides = source["abi"]["scalar_storage_strides"]
    output_strides = result["abi"]["scalar_storage_strides"]
    return {
        "source_ptr": _pointer(source), "weights_ptr": _pointer(weights),
        "indices_ptr": _pointer(indices), "output_ptr": _pointer(result),
        "experts": parameters["experts"], "width": width, "k": k, "tile": parameters["tile_n"],
        "source_route_stride": source_strides[-2] if len(source_strides) == 3 else 0,
        "source_feature_stride": source_strides[-1],
        "indices_stride": indices["abi"]["scalar_storage_strides"][-1],
        "output_route_stride": output_strides[-2], "output_feature_stride": output_strides[-1],
    }
