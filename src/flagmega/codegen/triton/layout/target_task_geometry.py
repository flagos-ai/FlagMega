# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout/target task geometry."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_BYTE_EMBEDDING_TILE as ASCEND_BYTE_EMBEDDING_TILE,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_GDN_CORE_ROWS_PER_LINE as ASCEND_GDN_CORE_ROWS_PER_LINE,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_gdn_v_split_geometry as ascend_gdn_v_split_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_inline_f16_projection_geometry as ascend_inline_f16_projection_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_small_block_tile_n as ascend_small_block_tile_n,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_split_k_vocab_geometry as ascend_split_k_vocab_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_wide_proj_geometry as ascend_wide_proj_geometry,
)
from flagmega.errors import CodegenError
from flagmega.ir import DType, VectorType


def _plan_ascend_hyper_inject(self, request):
    input_types = request.input_types
    capability = request.capability
    params = request.params

    from flagmega.codegen.triton.renderers.residual.hyper_inject import ascend_hyper_inject_tiles

    tasks = min(ascend_hyper_inject_tiles(input_types, params["elements_per_program"]), capability.vector_core_num)
    if tasks < 2:
        return None
    geometry, kind = (tasks, 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_tensor(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    result_type = request.result_type
    input_types = request.input_types
    capability = request.capability
    params = request.params

    from flagmega.abi.package.vectorization import elementwise_work_size

    tensors = input_types if self.family == "concat" else (result_type,)
    tensors = tuple(local_tensor_type(value) if isinstance(value, DistributedType) else value for value in tensors)
    if any(not isinstance(value, TensorType) or any(not dim.is_fixed for dim in value.shape) for value in tensors):
        return None
    if self.family == "elementwise":
        schedule = params["vector_schedule"]
        tile = schedule["physical"]["elements_per_program"]
        elements = (elementwise_work_size(tensors[0], schedule["contract"]),)
    else:
        tile = params["elements_per_program"]
        elements = tuple(
            prod(dim.fixed_value for dim in value.shape)
            * (value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1)
            for value in tensors
        )
    if tile <= 0 or sum(elements) < 2 * tile:
        return None
    total_tiles = sum(-(-size // tile) for size in elements)
    tasks = min(total_tiles, capability.vector_core_num)
    if tasks < 2:
        return None
    geometry, kind = (tasks, 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_quantized(self, request):
    from flagmega.ir import DistributedType, TensorType, TupleType, local_tensor_type

    result_type = request.result_type
    capability = request.capability
    params = request.params

    interleaved = self.family == "interleaved_projection"
    sparse = self.family.startswith("sparse_experts_")
    if interleaved and not isinstance(result_type, TupleType):
        return None
    result = result_type.fields[0] if interleaved else result_type
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if not isinstance(result, TensorType) or any(not d.is_fixed for d in result.shape):
        return None
    width = result.shape[-1].fixed_value
    if isinstance(result.dtype, VectorType):
        width *= prod(result.dtype.lanes)
    if interleaved:
        width *= result.shape[-2].fixed_value * 2
    elif self.family == "gated_block_fp8":
        width //= 4
    tile = params["block_n" if sparse else "tile_n"]
    if self.family == "block_fp8" and params.get("wide_schedule") == "proj":
        _, tasks = ascend_wide_proj_geometry(width, params, capability.vector_core_num)
    else:
        if width <= tile:
            return None
        tasks = -(-width // tile)
    geometry, kind = (tasks, 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_gdn_convolution(self, request):
    from flagmega.ir import DistributedType, TensorType, TupleType, local_tensor_type

    result_type = request.result_type
    capability = request.capability
    topology = request.topology
    params = request.params

    if not isinstance(result_type, TupleType):
        return None
    result = result_type.fields[0]
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if not isinstance(result, TensorType) or result.rank != 2 or not all(d.is_fixed for d in result.shape):
        return None
    width, tile = result.shape[1].fixed_value, params["tile_channels"]
    num_tiles = -(-width // tile)
    if num_tiles <= 1:
        return None
    cores = getattr(capability, "vector_core_num", None) or (2 * getattr(topology, "sm_count", 24))
    geometry, kind = (min(cores, num_tiles), 4), "ascend_rows"
    return geometry, kind


def _plan_ascend_recurrent_or_embedding(self, request):
    from flagmega.ir import DistributedType, TensorType, TupleType, local_tensor_type

    semantic_attrs = request.semantic_attrs
    result_type = request.result_type
    capability = request.capability
    params = request.params

    recurrent = self.family == "gdn_recurrent"
    if recurrent and not isinstance(result_type, TupleType):
        return None
    result = result_type.fields[0] if recurrent else result_type
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if not isinstance(result, TensorType) or result.rank != 2 or any(not d.is_fixed for d in result.shape):
        return None
    rows, width = (d.fixed_value for d in result.shape)
    if recurrent:
        heads = semantic_attrs["num_value_heads"]
        head_dim = semantic_attrs["value_head_dim"]
        if params.get("gdn_split_v") and params["gdn_vector_cores"] != capability.vector_core_num:
            raise CodegenError("Ascend split-V GDN must use the selected topology's vector cores.")
        if (
            self.variant not in ("persistent", "contiguous")
            or heads <= 1
            or width != heads * head_dim
            or self.variant == "persistent"
            and head_dim % params["tile_state"][1]
        ):
            return None
        geometry = heads, 4
    elif rows > 1 and semantic_attrs.get("weight_encoding") in ("Q4_0", "Q8_0"):
        geometry = rows, 4
    elif (
        rows == 1
        and result.dtype == DType.UINT8
        and width > ASCEND_BYTE_EMBEDDING_TILE
        and semantic_attrs.get("weight_encoding") is None
        and not semantic_attrs.get("post_ops")
    ):
        geometry = -(-width // ASCEND_BYTE_EMBEDDING_TILE), 4
    else:
        return None
    kind = "ascend_rows"
    return geometry, kind


def _plan_native_quantized_gemv(self, request):
    from flagmega.codegen.triton.programs.kernel_programs import native_gemv_task_geometry, q8_k256_tile
    from flagmega.ir import DistributedType, TensorType, TupleType, local_tensor_type

    semantic_attrs = request.semantic_attrs
    result_type = request.result_type
    input_types = request.input_types
    requested_warps = request.requested_warps
    q8_vectorized = request.q8_vectorized
    params = request.params
    kind = "gemv"

    attrs = semantic_attrs
    interleaved = self.family == "interleaved_projection"
    if interleaved and (not params.get("iq4_xs_dp4a") or not isinstance(result_type, TupleType)):
        return None
    result = result_type.fields[0] if interleaved else result_type
    result = local_tensor_type(result) if isinstance(result, DistributedType) else result
    if (
        not isinstance(result, TensorType)
        or result.rank != (3 if interleaved else 2)
        or any(not dim.is_fixed for dim in result.shape)
    ):
        return None
    rows, *features = (dim.fixed_value for dim in result.shape)
    lanes = attrs.get("output_lanes", ((), ()) if interleaved else ())
    width = prod(features) * prod(lanes[0] if interleaved else lanes)
    if interleaved:
        width *= 2
    if self.family == "gated_block_fp8":
        width //= 4
    encoding = attrs.get("weight_encoding")
    k = None
    if encoding == "Q8_0" and q8_vectorized and input_types:
        value = input_types[0]
        value = local_tensor_type(value) if isinstance(value, DistributedType) else value
        output_dtype = result.dtype.elem_type if isinstance(result.dtype, VectorType) else result.dtype
        if (
            isinstance(value, TensorType)
            and value.rank == 2
            and all(d.is_fixed for d in value.shape)
            and value.shape[0].fixed_value == 1
            and value.dtype in (DType.BFLOAT16, DType.FLOAT32)
            and output_dtype in (DType.BFLOAT16, DType.FLOAT32)
        ):
            k = value.shape[1].fixed_value
        if q8_k256_tile(width, k) is None:
            return None
    elif encoding not in ("Q6_K", "Q5_K", "IQ4_XS", "Q4_K", "Q4_0X8"):
        return None
    prepared = params.get("prequantize_q8_1")
    amd_dp4a = params.get("amd_q4_k_dp4a") or params.get("amd_q6_k_dp4a")
    geometry = native_gemv_task_geometry(
        encoding,
        rows,
        width,
        params["tile_n"],
        q8_k=k,
        q5_tile=params.get("dp4a_tile_n"),
        q5_warps=params.get("dp4a_warps"),
        iq4_tile=params.get("dp4a_tile_n") if params.get("iq4_xs_dp4a") else None,
        iq4_warps=params.get("dp4a_warps") if params.get("iq4_xs_dp4a") else None,
        iq4_gated=self.family == "gated_block_fp8",
        iq4_scheduled=bool(params.get("iq4_schedule")),
        prepared_warps=(requested_warps or 4) if prepared else None,
        amd_tile=params.get("dp4a_tile_n") if amd_dp4a else None,
    )
    if prepared:
        kind = "prepared_gemv"
    return geometry, kind
