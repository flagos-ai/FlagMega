# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense predicates."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import prod

from flagmega.abi.package.vectorization import (
    configured_vector_schedule,
)
from flagmega.ir import (
    DistributedType,
    DType,
    Node,
    NoneType,
    TensorType,
    VectorType,
    logical_type,
)
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.fusion.projection_logits_argmax import is_projection_view, scalar_row
from flagmega.ir.types.distributed_inference import all_broadcast
from flagmega.ir.types.distributed_type import ReduceOp, SBPBroadCast, SBPSplit, local_shape
from flagmega.ir.types.local_shard import local_shard_descriptor


def _local_leading_rows(value_type):
    """Product of the non-reduction leading extents (the GEMM M), or None.

    M==1 is the gemv regime (split-K floods CUs); M>1 is the GEMM regime where
    a tensor-core (WMMA) tl.dot kernel wins, so it drives the tir default.
    """

    shape = (
        local_shape(value_type) if isinstance(value_type, DistributedType)
        else logical_type(value_type).shape
    )
    if not shape or any(not dimension.is_fixed for dimension in shape[:-1]):
        return None
    return prod(dimension.fixed_value for dimension in shape[:-1])




def _supports_contiguous_descriptor_tiles(
    node: Node,
    module,
    *,
    block_k,
    tile_n,
) -> bool:
    """Check the local affine rectangles required by one descriptor load."""

    if (
        node.op != "math.matmul"
        or bool(node.attrs.get("transpose_a", False))
        or not isinstance(block_k, int)
        or isinstance(block_k, bool)
        or not isinstance(tile_n, int)
        or isinstance(tile_n, bool)
        or block_k <= 0
        or tile_n <= 0
    ):
        return False
    lhs = module.node_map[node.inputs[0]].type
    output = node.type
    lhs_type = logical_type(lhs)
    output_type = logical_type(output)
    if not isinstance(lhs_type, TensorType) or not isinstance(output_type, TensorType):
        return False
    lhs_k_axis = lhs_type.rank - 1
    output_n_axis = output_type.rank - 1
    if not _axis_has_contiguous_local_order(lhs, lhs_k_axis):
        return False
    if not _axis_has_contiguous_local_order(output, output_n_axis):
        return False
    lhs_dimensions = local_shape(lhs) if isinstance(lhs, DistributedType) else lhs_type.shape
    output_dimensions = (
        local_shape(output) if isinstance(output, DistributedType) else output_type.shape
    )
    lhs_extent = lhs_dimensions[lhs_k_axis].fixed_value
    output_extent = output_dimensions[output_n_axis].fixed_value
    lhs_extent = (
        None
        if lhs_extent is None
        else lhs_extent * _last_axis_lane_count(lhs_type)
    )
    output_extent = (
        None
        if output_extent is None
        else output_extent * _last_axis_lane_count(output_type)
    )
    return (
        lhs_extent is not None
        and output_extent is not None
        and lhs_extent >= block_k
        and output_extent >= tile_n
        and lhs_extent % block_k == 0
        and output_extent % tile_n == 0
    )


def _supports_packed_argmax(node, context, match):
    module = context.module
    result = node.type
    if (context.codegen_backend == "cpp"
            or node.op != "ftt.packed_matmul" or has_ops(node.attrs) or node.attrs.get("fused_reduce")
            or any(not isinstance(module.node_map[value].type, NoneType) for value in node.inputs[2:])
            or not isinstance(result, DistributedType) or result.partial is not None
            or result.exclusive is not None or set(result.placement.hierarchy_levels) != {"b"}
            or not isinstance(result.axis_policies[0], SBPBroadCast)
            or not isinstance(result.axis_policies[-1], SBPSplit)
            or set(result.axis_policies[-1].hierarchy_axes) != set(range(len(result.placement.hierarchy)))
            or any(module.node_map[value].op == "distributed.boxing" for value in match.adapters)):
        return False
    dtype, shape = scalar_row(result)
    lhs = module.node_map[node.inputs[0]].type
    logits = module.node_map[match.logits].type
    sampler = module.node_map[match.sampler].type
    entry_outputs = module.function_map[module.entry].outputs
    return (
        len(shape) == 2 and shape[0] == 1 and shape[1] < (1 << 31)
        and match.public_logits in entry_outputs and match.sampler in entry_outputs
        and all_broadcast(lhs)
        and isinstance(logits, DistributedType) and logits.placement == result.placement
        and all_broadcast(sampler)
        and (match.cast is None or (
            dtype == DType.BFLOAT16
            and all(module.node_map[value].op == "tensors.bitcast" for value in match.adapters)
        ))
    )


def _closed_projection_norm(node, module):
    """Find a normalization whose value is used exclusively as this GEMV row."""
    public = {value for function in module.functions for value in function.outputs}
    uses = {}
    for consumer in module.nodes:
        for value in consumer.inputs:
            uses[value] = uses.get(value, 0) + 1
    current = module.node_map[node.inputs[0]]
    views = []
    while current.id not in public and uses[current.id] == 1:
        if current.op == "nn.rms_norm":
            raw, scale = current.inputs
            if (current.attrs.get("compute_profile", "default") == "default"
                    and not has_ops(current.attrs)
                    and _complete_norm_rows(module, current, raw, scale)):
                return current.id, tuple(views)
            break
        if current.op == "ftt.gather_reduce_norm_apply":
            stats, raw, scale, bias = current.inputs
            partial = module.node_map[stats].type
            if (not current.attrs["use_mean"] and current.attrs["axis"] in (-1, 1)
                    and not current.attrs.get("input_dtype") and not current.attrs.get("output_dtype")
                    and not has_ops(current.attrs)
                    and _complete_norm_rows(module, current, raw, scale, bias)
                    and isinstance(partial, DistributedType) and partial.partial is not None
                    and partial.placement == current.type.placement
                    and tuple(partial.partial.axes) == tuple(range(len(partial.placement.hierarchy)))
                    and scalar_row(partial) == (DType.FLOAT32, (1, 1, 1))):
                return current.id, tuple(views)
            break
        if len(current.inputs) != 1 or current.op == "distributed.boxing":
            break
        source = module.node_map[current.inputs[0]]
        if not is_projection_view(source, current):
            break
        views.append(current.id)
        current = source
    return None, ()


def _complete_norm_rows(module, norm, raw, *affine):
    row = scalar_row(norm.type)
    if row is None:
        return False
    dtype, shape = row
    if dtype != DType.BFLOAT16 or len(shape) != 2 or shape[0] != 1:
        return False
    raw_type = module.node_map[raw].type
    affine_types = tuple(module.node_map[value].type for value in affine)
    return (
        scalar_row(raw_type) == (DType.BFLOAT16, shape)
        and all(scalar_row(value) == (DType.BFLOAT16, shape[1:]) for value in affine_types)
        and all(isinstance(value, DistributedType) and all_broadcast(value) and value.placement == norm.type.placement
                for value in (norm.type, raw_type, *affine_types))
    )

def _supports_packed_descriptor_tiles(
    node: Node,
    module,
    *,
    block_k,
    tile_n,
    affine_rhs: bool = False,
    allow_output_tail: bool = False,
) -> bool:
    """Prove that each packed descriptor issue names one affine rectangle."""

    if (
        node.op != 'ftt.packed_matmul'
        or not isinstance(block_k, int)
        or isinstance(block_k, bool)
        or not isinstance(tile_n, int)
        or isinstance(tile_n, bool)
        or block_k <= 0
        or tile_n <= 0
    ):
        return False
    lhs = module.node_map[node.inputs[0]].type
    rhs = module.node_map[node.inputs[1]].type
    output = node.type
    lhs_type = logical_type(lhs)
    rhs_type = logical_type(rhs)
    output_type = logical_type(output)
    if (
        not isinstance(lhs_type, TensorType)
        or not isinstance(output_type, TensorType)
        or not isinstance(rhs_type, TensorType)
        or not isinstance(rhs_type.dtype, VectorType)
        or rhs_type.dtype.lanes != (8, 2, 8)
    ):
        return False
    if affine_rhs:
        # An owner table encodes RHS global strides. LHS and result use the
        # ordinary scalar local-shard address mapper, not TMA descriptors.
        if not all(_axis_has_affine_local_order(rhs, axis) for axis in range(rhs_type.rank)):
            return False
    elif not all((
        _axis_has_contiguous_local_order(lhs, lhs_type.rank - 1),
        _axis_has_contiguous_local_order(rhs, rhs_type.rank - 2),
        _axis_has_contiguous_local_order(rhs, rhs_type.rank - 1),
        _axis_has_contiguous_local_order(output, output_type.rank - 1),
    )):
        return False
    local_k = _local_scalar_last_axis_extent(lhs)
    local_n = _local_scalar_last_axis_extent(output)
    return (
        local_k is not None
        and local_n is not None
        and local_k >= block_k
        and local_n >= tile_n
        and local_k % block_k == 0
        and (allow_output_tail or local_n % tile_n == 0)
    )






@lru_cache(maxsize=1024)
def _axis_has_affine_local_order(value, axis: int) -> bool:
    if not isinstance(value, DistributedType):
        return True
    return all(
        local_shard_descriptor(value, owner).axes[axis].affine_stride is not None
        for owner in product(*(range(extent) for extent in value.placement.hierarchy))
    )


def _axis_has_contiguous_local_order(value, axis: int) -> bool:
    if not isinstance(value, DistributedType):
        return True
    policy = value.axis_policies[axis]
    return isinstance(policy, SBPBroadCast) or (
        isinstance(policy, SBPSplit) and policy.is_contiguous
    )


def _local_scalar_last_axis_extent(value) -> int | None:
    logical = logical_type(value)
    if not isinstance(logical, TensorType):
        return None
    shape = local_shape(value) if isinstance(value, DistributedType) else logical.shape
    if not shape or not shape[-1].is_fixed:
        return None
    return shape[-1].fixed_value * _last_axis_lane_count(logical)




def _supports_lhs_staging(implementation, value_type) -> bool:
    """Check a bounded Shared LHS resource against scalar local capacity."""

    capacity = implementation.parameters.get("lhs_stage_extent")
    if capacity is None:
        return True
    pipeline = implementation.transfer_pipeline
    if pipeline is not None and pipeline.consumer_shared_workspace_indices:
        lhs_workspace = implementation.shared_workspaces[pipeline.consumer_shared_workspace_indices[0]]
        if _scalar_dtype(logical_type(value_type)) != lhs_workspace.type.dtype:
            return False
    extent = _local_scalar_last_axis_extent(value_type)
    if implementation.parameters.get("lhs_copy_kind") in {"async", "prefer_async"}:
        from flagmega.codegen.triton.layout.row_transfer import has_full_static_rows

        tile = implementation.parameters.get("lhs_copy_tile")
        if (not isinstance(tile, int) or isinstance(tile, bool) or tile <= 0
                or extent is None or extent % tile or not has_full_static_rows(value_type)):
            return False
    return (
        isinstance(capacity, int)
        and not isinstance(capacity, bool)
        and capacity > 0
        and extent is not None
        and 0 < extent <= capacity
    )


def _output_partition_owner_count(value_type) -> int:
    if not isinstance(value_type, DistributedType):
        return 1
    policy = value_type.axis_policies[-1]
    if not isinstance(policy, SBPSplit):
        return 1
    result = 1
    for axis in policy.hierarchy_axes:
        result *= value_type.placement.hierarchy[axis]
    return result


def _local_norm_stats_partition_axes(value_type, stats_type) -> tuple[int, ...] | None:
    """Validate the local-shard statistics contract of a direct GEMV.

    A normal kernel computes only the local output shard.  Consequently its
    square sum is materialized when N is broadcast, or is Sum-partial over
    exactly the placement axes that partition N.  This is the same generic
    local-buffer contract used by nncase's PackedMatMulNormStats TIR and does
    not depend on a model shape or target architecture.
    """

    if not isinstance(value_type, DistributedType):
        return () if not isinstance(stats_type, DistributedType) else None
    if (
        not isinstance(stats_type, DistributedType)
        or stats_type.placement != value_type.placement
    ):
        return None
    output_policy = value_type.axis_policies[-1]
    if isinstance(output_policy, SBPBroadCast):
        axes: tuple[int, ...] = ()
    elif isinstance(output_policy, SBPSplit):
        axes = tuple(output_policy.hierarchy_axes)
    else:
        return None
    partial = stats_type.partial
    if not axes:
        return () if partial is None else None
    if (
        partial is None
        or partial.reduce_op is not ReduceOp.SUM
        or tuple(partial.axes) != axes
    ):
        return None
    return axes


def _configure_dense_implementation(
    context,
    implementation,
    vector_contract,
    distribution_contract,
    *,
    semantic_parameters=None,
    facts=None,
):
    tile_n = int(implementation.parameters["tile_n"])
    lane_count = int(vector_contract["lane_count"])
    if vector_contract["kind"] != "scalar" and tile_n % lane_count:
        raise ValueError(
            f"Dense implementation {implementation.id!r} tile_n={tile_n} does not "
            f"preserve vector lane group {lane_count}."
        )
    parameters = dict(semantic_parameters or {})
    parameters["distribution_schedule"] = dict(distribution_contract)
    parameters["vector_schedule"] = configured_vector_schedule(
        vector_contract,
        lowering="output_tile",
        tile_n=tile_n,
    )
    return context.configure_implementation(
        implementation,
        semantic_parameters=parameters,
        facts=facts,
    )


def _scalar_dtype(value: TensorType):
    return value.dtype.elem_type if isinstance(value.dtype, VectorType) else value.dtype


def _last_axis_lane_count(value: TensorType) -> int:
    if not isinstance(value.dtype, VectorType):
        return 1
    # PackedMatMul carries its one output-N lane in the last physical axis.
    return value.dtype.lane_count
