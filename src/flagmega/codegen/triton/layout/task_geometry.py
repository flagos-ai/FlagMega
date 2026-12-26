# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout/task geometry."""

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
from flagmega.ir import DType, VectorType, logical_type


def _plan_sm120_projection(self, request):
    semantic_attrs = request.semantic_attrs
    input_types = request.input_types
    params = request.params

    from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import task_geometry

    tasks, _ = task_geometry(self.family, {**params, **semantic_attrs}, input_types)
    if tasks <= 1:
        return None
    geometry, kind = (tasks, params["num_warps"]), "tensor"
    return geometry, kind


def _plan_compact_tensor(self, request):
    result_type = request.result_type
    params = request.params

    from flagmega.codegen.triton.families.static_tensor import FUSED_TENSOR_FAMILIES, plan_task_geometry

    geometry = plan_task_geometry(self.family, result_type, params["num_warps"], parameters=params)
    if geometry[0] <= 1 and self.family not in FUSED_TENSOR_FAMILIES:
        return None
    kind = "tensor"
    return geometry, kind


def _plan_fixed_tensor(self, request):
    result_type = request.result_type
    params = request.params

    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_tensor_tile_count

    tasks = fixed_tensor_tile_count(result_type, params["fixed_tensor_tile"], params.get("vector_schedule"))
    if tasks <= 1:
        return None
    geometry, kind = (tasks, 4), "tensor"
    return geometry, kind


def _plan_amd_block_fp8_wmma(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    result_type = request.result_type
    params = request.params
    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if not isinstance(result, TensorType) or result.rank != 2 or any(not dim.is_fixed for dim in result.shape):
        return None
    rows, width = (dim.fixed_value for dim in result.shape)
    if isinstance(result.dtype, VectorType):
        width *= prod(result.dtype.lanes)
    tiles = -(-rows // params["tile_m"]) * -(-width // params["tile_n"])
    return (tiles, params["compute_num_warps"]), "wmma_tiles"


def _plan_amd_routed_wmma(self, request):
    from flagmega.ir import DistributedType, local_tensor_type
    from flagmega.ir.ops.nn.moe.group_routes import group_layout

    params = request.params
    bank = request.input_types[2]
    bank = local_tensor_type(bank) if isinstance(bank, DistributedType) else bank
    experts, rows = bank.shape[0].fixed_value, bank.shape[1].fixed_value
    result_type = request.result_type
    value = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    tiles = group_layout(value.shape[0].fixed_value, experts, request.semantic_attrs["group_rows"])[3]
    tasks = tiles * (rows // params["tile_n"] if self.family == "routed_bank_gate_up" else params["column_splits"])
    return (tasks, params["compute_num_warps"]), "wmma_tiles"


def _plan_dsa_prefill_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    params = request.params
    query = request.input_types[0]
    query = local_tensor_type(query) if isinstance(query, DistributedType) else query
    state = request.input_types[2]
    cache = (
        next(value for _, value in state.fields)
        if hasattr(state, "fields") and not hasattr(state, "shape")
        else state
    )
    cache = local_tensor_type(cache) if isinstance(cache, DistributedType) else cache
    tasks = query.shape[0].fixed_value * cache.shape[-2].fixed_value
    return (-(-tasks // params["rows_per_cta"]), params["compute_num_warps"]), "tensor"


def _plan_amd_split_wmma(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    params = request.params
    result_type = request.result_type
    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    rows, width = (dim.fixed_value for dim in result.shape)
    return (-(-rows // params["tile_m"]) * (width // params["tile_n"]), params["compute_num_warps"]), "wmma_tiles"


def _plan_hc_inject_norm_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    inverse = request.result_type.fields[-1]
    inverse = local_tensor_type(inverse) if isinstance(inverse, DistributedType) else inverse
    return (prod(dim.fixed_value for dim in inverse.shape), request.params["compute_num_warps"]), "rows"


def _plan_hyper_inject_routed_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    streams = request.input_types[0]
    streams = local_tensor_type(streams) if isinstance(streams, DistributedType) else streams
    return (streams.shape[0].fixed_value, request.params["compute_num_warps"]), "rows"


def _plan_token_rows(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    first = request.input_types[0]
    rows = local_tensor_type(first) if isinstance(first, DistributedType) else first
    return (rows.shape[0].fixed_value // request.params["tokens_per_cta"], request.params["compute_num_warps"]), "rows"


def _plan_gdn_prefill_tiles(self, request):
    from flagmega.ir import DistributedType, local_tensor_type

    params = request.params
    value = request.input_types[0]
    value = local_tensor_type(value) if isinstance(value, DistributedType) else value
    rows, channels = (dim.fixed_value for dim in value.shape)
    tasks = -(-rows // params["tile_tokens"]) * (channels // params["tile_channels"])
    return (tasks // params["warps_per_cta"], params["warps_per_cta"]), "tensor"


def _plan_gdn_whole_head(self, request):
    semantic_attrs = request.semantic_attrs
    params = request.params

    tasks = self.facts.get("tasks_per_owner", semantic_attrs.get("num_value_heads"))
    if self.facts.get("packed_head_projection"):
        tasks *= semantic_attrs["value_head_dim"] // params["tile_state"][1]
    if not tasks:
        return None
    geometry = tasks, params["num_warps"]
    kind = "recurrent"
    return geometry, kind


def _plan_dense_warp_gemv(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    result_type = request.result_type
    params = request.params
    kind = "gemv"

    value = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if not isinstance(value, TensorType) or not value.shape[-1].is_fixed:
        return None
    geometry = value.shape[-1].fixed_value // params["tile_n"], params["compute_num_warps"]
    if self.contract.get("architecture") == "c220":
        kind = "ascend_rows"
    return geometry, kind


def _plan_greedy_sample(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    input_types = request.input_types
    capability = request.capability
    topology = request.topology
    workspaces = request.workspaces
    params = request.params

    from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_phase_geometry

    (logits,) = input_types
    logits = local_tensor_type(logits) if isinstance(logits, DistributedType) else logits
    if not isinstance(logits, TensorType) or logits.rank != 2 or not all(dim.is_fixed for dim in logits.shape):
        return None
    batch, vocab_size = (dim.fixed_value for dim in logits.shape)
    scratch = {workspace.name: workspace.type.shape for workspace in workspaces}
    shape = scratch.get("partial_max", ())
    if (
        len(shape) != 2
        or scratch.get("partial_index") != shape
        or not all(dim.is_fixed for dim in shape)
        or shape[0].fixed_value != batch
    ):
        return None
    if "ascend_greedy_cores" in params:
        from flagmega.codegen.triton.programs.kernel_programs import greedy_sample_strided_workers

        cores = getattr(capability, "vector_core_num", None) or getattr(topology, "sm_count", None)
        if cores != params["ascend_greedy_cores"]:
            return None
        workers = greedy_sample_strided_workers(vocab_size, params["vocab_tile"], cores)
        if workers <= 1 or workers != shape[1].fixed_value:
            return None
        geometry, kind = (workers, 4), "ascend_greedy_sample"
    else:
        if getattr(capability, "arch", None) == "c220":
            return None
        phased = greedy_sample_phase_geometry(
            vocab_size,
            params["vocab_tile"],
            shape[1].fixed_value,
            getattr(topology, "sm_count", None),
        )
        if phased is None:
            return None
        owner_ctas, _, partials_warps, _ = phased
        geometry, kind = (owner_ctas, partials_warps), "greedy_sample"
    return geometry, kind


def _plan_rms_norm_rope(self, request):
    result_type = request.result_type
    params = request.params

    from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor

    shape = scalar_tensor(result_type).shape
    if shape[0].value != 1 or not shape[1].is_fixed:
        return None
    heads = shape[1].fixed_value
    geometry, kind = (min(heads, params.get("vector_cores", heads)), params["num_warps"]), "rms_norm_rope"
    return geometry, kind


def _plan_dsa_split_kv(self, request):
    semantic_attrs = request.semantic_attrs
    input_types = request.input_types
    topology = request.topology
    params = request.params

    from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import dsa_decode_geometry

    split = dsa_decode_geometry(semantic_attrs, input_types, params, topology)
    if split is None:
        return None
    geometry, kind = (split.combine_grid, params["num_warps"]), "gqa_split_kv"
    return geometry, kind


def _plan_fp32_router_logits(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    result_type = request.result_type
    params = request.params

    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if not isinstance(result, TensorType) or result.rank != 2 or not result.shape[1].is_fixed:
        return None
    experts = result.shape[1].fixed_value
    weights = logical_type(request.input_types[1])
    rows_per_cta = (
        4 if weights.dtype == DType.BFLOAT16 and experts >= 128 and experts % 4 == 0
        and weights.shape[-1].fixed_value % 256 == 0 and params["tile_k"] == 256 else 1
    )
    geometry = experts // rows_per_cta, params["num_warps"]
    kind = "router_logits"
    return geometry, kind


def _plan_weight_only_gemv(self, request):
    from flagmega.ir import DistributedType, TensorType, local_tensor_type

    params = request.params
    result_type = request.result_type
    input_types = request.input_types
    semantic_attrs = request.semantic_attrs

    from flagmega.codegen.triton.programs.kernel_programs import (
        int8_gemv_task_geometry,
        nvfp4_gemv_task_geometry,
    )

    result = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if (not isinstance(result, TensorType) or result.rank != 2
            or any(not dim.is_fixed for dim in result.shape)):
        return None
    rows, width = (dim.fixed_value for dim in result.shape)
    width *= prod(semantic_attrs.get("output_lanes", ()))
    value = input_types[0]
    value = local_tensor_type(value) if isinstance(value, DistributedType) else value
    if not isinstance(value, TensorType) or value.rank != 2 or not value.shape[-1].is_fixed:
        return None
    owners = (result_type.placement.physical_level_size("b")
              if isinstance(result_type, DistributedType) else 1)
    if params.get("nvfp4_gemv"):
        geometry = nvfp4_gemv_task_geometry(rows, width, value.shape[-1].fixed_value)
        kind = "nvfp4_gemv"
    else:
        geometry = int8_gemv_task_geometry(
            rows, width, value.shape[-1].fixed_value, owners,
            shape_tuning=params.get("int8_shape_tuning", False),
            reuse_rows=params.get("int8_reuse_rows", False),
            block_k=semantic_attrs.get("weight_block_k", 128),
        )
        kind = "int8_gemv" if width < 32768 else "gemv"
    return geometry, kind
