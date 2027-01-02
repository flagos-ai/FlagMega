# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local RMSNorm and native normalization call bindings."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _logical_dimensions,
    _pointer,
    _static_shape,
    _tensor_type,
    _triton_dtype,
    _unflattened_coordinates,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.compiler.core.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.compiler.ops.norm.codegen.triton.layout import _norm_apply_parameter_offset
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization
from flagmega.ir.types.axis import normalize_axis

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )


def _rms_norm_row_partition(node: Node, context: TritonCandidateContext) -> tuple[int | None, dict | None]:
    from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import (
        fixed_row_tile,
        uses_fixed_tensor_tiles,
    )
    from flagmega.ir.types.distributed_inference import tensor_of

    row_tile = None
    row_task_mapping = None
    out_tensor = tensor_of(node.type)
    if out_tensor.rank >= 2 and all(dim.is_fixed for dim in out_tensor.shape[:-1]):
        outer_rows = prod(dim.fixed_value for dim in out_tensor.shape[:-1])
        large_tensor = uses_fixed_tensor_tiles(node, context)
        if large_tensor or (
            outer_rows >= 8 and _single_owner_multi_cta(node, context)
        ):
            row_tile = fixed_row_tile(outer_rows, context, min_rows=2 if large_tensor else None)
    elif (
        out_tensor.rank >= 2
        and not out_tensor.shape[0].is_fixed
        and all(dim.is_fixed for dim in out_tensor.shape[1:-1])
        and node.metadata.get("kernel_program_kind") in (None, "ordinary")
    ):
        from flagmega.ir import DistributedType
        from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        mesh = effective_execution_mesh(context.module, node)
        hardware = getattr(context.target, "hardware", None)
        single_block_type = (
            not isinstance(node.type, DistributedType)
            or node.type.placement.physical_level_size("b") == 1
        )
        thresholds = getattr(hardware, "policy_thresholds", None)
        min_bytes = getattr(thresholds, "multi_cta_min_bytes", 32768) or 32768
        max_rows = out_tensor.shape[0].maximum
        elem_bytes = getattr(out_tensor.dtype, "itemsize", None) or getattr(
            getattr(out_tensor.dtype, "elem_type", None), "itemsize", 4
        )
        max_nbytes = (
            max_rows * prod(dim.fixed_value for dim in out_tensor.shape[1:]) * elem_bytes
            if max_rows is not None and all(dim.is_fixed for dim in out_tensor.shape[1:])
            else None
        )
        if (
            context.codegen_backend in (None, "triton")
            and hardware is not None
            and hardware.execution_model != "simd"
            and single_block_type
            and mesh in (None, ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic())
            and max_nbytes is not None
            and max_nbytes >= min_bytes
        ):
            outer_factor = prod((dim.fixed_value for dim in out_tensor.shape[1:-1]), start=1)
            outer_work = out_tensor.shape[0] if outer_factor == 1 else out_tensor.shape[0] * outer_factor
            row_task_mapping = TaskLaunchRecipe(outer_work, 1, "ordinary").to_data()
    return row_tile, row_task_mapping


@register_triton_candidate_provider
class RmsNormCandidateProvider:
    op_names = frozenset({"nn.rms_norm"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import _default_proposal

        contract = vectorization_contract(node)
        row_tile, row_task_mapping = _rms_norm_row_partition(node, context)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "vector_schedule": _rms_vector_schedule(
                        contract, implementation.parameters
                    ),
                    **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
                    **({"task_mapping": row_task_mapping} if row_task_mapping is not None else {}),
                },
                facts={"local_shard_reduction": True},
            )
            for implementation in context.implementations(
                "rms_norm",
                schedule="local",
                fuse_consumer=False,
            )
            if "rms_norm_concat" not in implementation.contract.get("fusion_kinds", ())
        )
        return _default_proposal(context, node, "rms_norm", candidates)


def _single_owner_multi_cta(node: Node, context: TritonCandidateContext) -> bool:
    from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

    mesh = effective_execution_mesh(context.module, node)
    hardware = getattr(getattr(context, "target", None), "hardware", None)
    thresholds = getattr(hardware, "policy_thresholds", None)
    return (
        getattr(thresholds, "multi_cta_min_bytes", None) is not None
        and mesh is not None
        and mesh.shape == (1,)
        and mesh.mapping == "row_major"
    )


def _rms_vector_schedule(contract, parameters):
    return configured_vector_schedule(
        contract,
        lowering="local_reduction",
        block_size=int(parameters["block_size"]),
    )


@register_builtin_family_encoder('rms_norm', category='norm')
def _rms_norm_call(raw) -> dict[str, object]:
    if raw["variant"] == "portable_tap_pack":
        from flagmega.compiler.ops.norm.codegen.triton.fused_regions import encode_rms_norm_tap_pack

        return encode_rms_norm_tap_pack(raw, _encode_rms_norm)
    return _encode_rms_norm(raw, _buffer(raw, "outputs", "result"))


def _encode_rms_norm(raw, result) -> dict[str, object]:
    if raw["inputs"] and raw["inputs"][0]["formal"] == "value":
        value = _buffer(raw, "inputs", "value")
        weight = _buffer(raw, "inputs", "weight")
    else:
        value = raw["inputs"][0]["buffers"][0]
        weight = raw["inputs"][1]["buffers"][0]
    value_abi = value["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    value_logical_shape = _logical_dimensions(value_abi)
    weight_logical_shape = _logical_dimensions(weight_abi)
    if not logical_shape or value_logical_shape != logical_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must have one identical, non-empty "
            "logical shape."
        )
    broadcastable_suffix_weight = (
        1 <= len(weight_logical_shape) <= len(logical_shape)
        and weight_logical_shape[-1] == logical_shape[-1]
        and all(
            w == v or (w.is_fixed and w.fixed_value == 1)
            for w, v in zip(
                weight_logical_shape[:-1],
                logical_shape[len(logical_shape) - len(weight_logical_shape):-1],
                strict=True,
            )
        )
    )
    if not logical_shape[-1].is_fixed or not broadcastable_suffix_weight:
        raise CodegenError(
            "TIR RMSNorm weight must broadcast over a suffix ending in the normalized last axis: "
            f"expected suffix of {logical_shape}, got {weight_logical_shape}."
        )

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    value_local_shape = _static_shape(value_abi, "local_capacity_shape")
    if value_local_shape != local_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must expose the same local shard "
            "capacity; insert explicit Boxing before code generation."
        )
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    if lane_count <= 0:
        raise CodegenError("TIR RMSNorm requires a positive scalar lane count.")
    for name, abi in (("value", value_abi), ("weight", weight_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR RMSNorm value/weight/result vector lanes must match; "
                f"{name} differs from the result."
            )

    outer_shape = local_shape[:-1]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "rms_outer_index"
    )
    physical_inner = (
        "rms_reduction_offsets"
        if lane_count == 1
        else f"((rms_reduction_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((rms_reduction_offsets) % {lane_count})"
    )
    local_coordinates = (*outer_coordinates, physical_inner)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    source_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(value_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    result_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import fixed_row_partition
    from flagmega.contracts.hardware_model import PolicyThresholds

    defaults = PolicyThresholds()
    outer_capacity = prod(outer_shape, start=1)
    reduction_capacity = local_shape[-1] * lane_count
    row_tile = raw["parameters"].get("fixed_row_tile")
    base_block = int(raw["parameters"]["block_size"])
    if reduction_capacity <= defaults.norm_single_pass_max_elements:
        block_size = max(base_block, 1 << (reduction_capacity - 1).bit_length())
    elif row_tile is not None:
        block_size = max(base_block, defaults.norm_tiled_min_block)
    else:
        block_size = base_block
    row_partition = (
        {"task_partition": fixed_row_partition(outer_capacity, row_tile)}
        if row_tile is not None and outer_capacity > row_tile
        else {}
    )
    tile = _bounded_vector_tile(
        block_size,
        reduction_capacity,
        name="RMSNorm block_size",
    )
    return {
        **row_partition,
        "value": _pointer(value),
        "weight": _pointer(weight),
        "result": _pointer(result),
        "partial_stats": None,
        "lane_coordinate": lane_coordinate,
        "outer_capacity": outer_capacity,
        "reduction_capacity": reduction_capacity,
        "normalization_size": logical_shape[-1].fixed_value * lane_count,
        **({"active_outer": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "active": f"({source_active}) & ({result_active})",
        "writer_active": _canonical_writer_active(result_abi),
        "value_offset": _access_in_result_domain(
            value_abi,
            result_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "weight_offset": _norm_apply_parameter_offset(
            weight_abi,
            result_abi,
            len(logical_shape) - 1,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "weight",
        ),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "epsilon": repr(float(raw.get("semantic_attrs", {}).get("epsilon", 0.0))),
        "weight_bias": repr(float(raw.get("semantic_attrs", {}).get("weight_bias", 0.0))),
        "apply_silu": bool(raw.get("semantic_attrs", {}).get("apply_silu", False)),
        "fp32_scale_mul": bool(raw.get("semantic_attrs", {}).get("fp32_scale_mul", False)),
        "norm_store_type": _triton_dtype(
            str(raw.get("semantic_attrs", {}).get("norm_store_dtype", result_abi["scalar_dtype"])),
        ),
        "single_pass": reduction_capacity <= tile,
        "tile": tile,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        **(
            {
                "row_tile_task": True,
                "task_launch_recipe": raw["parameters"]["task_mapping"],
                "requires_task_launch": True,
            }
            if "task_mapping" in raw["parameters"]
            else {}
        ),
    }


@register_builtin_family_encoder('l2_normalization', category='norm')
def l2_normalization_call(raw):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer
    from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import fixed_row_partition
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    attrs = L2Normalization.normalize_attrs(raw["semantic_attrs"])
    value_type = _tensor_type(source["abi"])
    if L2Normalization.infer_type((Node("input", "builtin.var", (), value_type),), attrs) != _tensor_type(
        result["abi"]
    ):
        raise CodegenError("L2Normalization result ABI disagrees with its reduction contract.")
    axes = tuple(normalize_axis(axis, len(source["abi"]["local_capacity_shape"])) for axis in attrs["axes"])
    base_tile = int(raw["parameters"]["elements_per_program"])
    domain = local_reduction_domain(
        source["abi"], axes, base_tile,
        dynamic_rows=bool(raw.get("dynamic_active_prefix", False)),
    )
    capacity = int(domain["capacity"])
    from flagmega.contracts.hardware_model import PolicyThresholds

    if capacity <= PolicyThresholds().norm_single_pass_max_elements:
        tile = max(base_tile, 1 << (max(capacity, 1) - 1).bit_length())
        domain = {**domain, "tile": tile}
    row_tile = raw["parameters"].get("fixed_row_tile")
    rows = int(domain["rows"]) if isinstance(domain["rows"], int) else None
    row_partition = (
        {"task_partition": fixed_row_partition(rows, row_tile)}
        if row_tile is not None and rows is not None and rows > row_tile
        else {}
    )
    group = attrs.get("reduction_group_size", 1)
    groups = capacity // group
    grouped_domain = local_reduction_domain(source["abi"], axes, base_tile,
                                            reduction_index="_fm_group_offsets")
    return {**domain, **row_partition, "source": _pointer(source), "result": _pointer(result),
            "single_pass": group == 1 and capacity <= int(domain["tile"]),
            "reduction_group_size": group, "group_tile": 1 << (max(groups, 1) - 1).bit_length(),
            "group_active": grouped_domain["active"],
            "group_source_offset": emit_local_scalar_offset(source["abi"], grouped_domain["coordinates"]),
            "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
            "result_offset": emit_local_scalar_offset(result["abi"], domain["coordinates"]),
            "writer_active": _canonical_writer_active(result["abi"]),
            "epsilon": repr(attrs["epsilon"]), "epsilon_add": attrs["epsilon_mode"] == "add",
            "accurate_math": attrs.get("math_mode", "fast") == "accurate",
            "reciprocal_multiply": attrs["division_mode"] == "reciprocal_multiply"}


@register_triton_candidate_provider
class LayerNormCandidateProvider:
    op_names = frozenset({"nn.layer_norm"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import _default_proposal
        from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import (
            fixed_row_tile,
            uses_fixed_tensor_tiles,
        )
        from flagmega.ir.types.distributed_inference import tensor_of

        if node.attrs.get("variance_mode") == "centered":
            return None
        row_tile = None
        out_tensor = tensor_of(node.type)
        if out_tensor.rank >= 2 and all(dim.is_fixed for dim in out_tensor.shape[:-1]):
            outer_rows = prod(dim.fixed_value for dim in out_tensor.shape[:-1])
            large_tensor = uses_fixed_tensor_tiles(node, context)
            if large_tensor or (
                outer_rows >= 8 and _single_owner_multi_cta(node, context)
            ):
                row_tile = fixed_row_tile(outer_rows, context, min_rows=2 if large_tensor else None)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
                },
                facts={"local_shard_reduction": True},
            )
            for implementation in context.implementations("layer_norm", schedule="local")
        )
        return _default_proposal(context, node, "layer_norm", candidates)


@register_builtin_family_encoder('layer_norm', category='norm')
def _layer_norm_call(raw) -> dict[str, object]:
    from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import fixed_row_partition

    value = _buffer(raw, "inputs", "input")
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    result = _buffer(raw, "outputs", "result")
    value_abi, scale_abi, bias_abi, result_abi = value["abi"], scale["abi"], bias["abi"], result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    outer_shape = local_shape[:-1]
    outer_coordinates = _unflattened_coordinates(outer_shape, "ln_outer_index")
    physical_inner = "ln_offsets" if lane_count == 1 else f"((ln_offsets) // {lane_count})"
    lane_coordinate = None if lane_count == 1 else f"((ln_offsets) % {lane_count})"
    local_coordinates = (*outer_coordinates, physical_inner)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    source_active = " & ".join(
        f"(({c}) < ({emit_active_extent(value_abi, ax)}))" for ax, c in enumerate(local_coordinates)
    ) or "True"
    result_active = " & ".join(
        f"(({c}) < ({emit_active_extent(result_abi, ax)}))" for ax, c in enumerate(local_coordinates)
    ) or "True"
    domain = {"local_coordinates": local_coordinates, "logical_coordinates": logical_coordinates}
    from flagmega.contracts.hardware_model import PolicyThresholds

    defaults = PolicyThresholds()
    outer_capacity = prod(outer_shape, start=1)
    reduction_capacity = local_shape[-1] * lane_count
    row_tile = raw["parameters"].get("fixed_row_tile")
    base_block = int(raw["parameters"]["block_size"])
    if reduction_capacity <= defaults.norm_single_pass_max_elements:
        block_size = max(base_block, 1 << (reduction_capacity - 1).bit_length())
    elif row_tile is not None:
        block_size = max(base_block, defaults.norm_tiled_min_block)
    else:
        block_size = base_block
    row_partition = (
        {"task_partition": fixed_row_partition(outer_capacity, row_tile)}
        if row_tile is not None and outer_capacity > row_tile
        else {}
    )
    attrs = raw.get("semantic_attrs", {})
    axis = len(logical_shape) - 1
    return {
        **row_partition,
        "value": _pointer(value),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "result": _pointer(result),
        "outer_capacity": outer_capacity,
        "reduction_capacity": reduction_capacity,
        "normalization_size": logical_shape[-1].fixed_value * lane_count,
        **({"active_outer": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "active": f"({source_active}) & ({result_active})",
        "writer_active": _canonical_writer_active(result_abi),
        "value_offset": _access_in_result_domain(value_abi, result_abi, domain, lane_coordinate=lane_coordinate),
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi, result_abi, axis, local_coordinates, logical_coordinates, lane_coordinate, "scale",
        ),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi, result_abi, axis, local_coordinates, logical_coordinates, lane_coordinate, "bias",
        ),
        "result_offset": emit_local_scalar_offset(result_abi, local_coordinates, lane_coordinate=lane_coordinate),
        "epsilon": repr(float(attrs.get("epsilon", 1e-6))),
        "use_mean": bool(attrs.get("use_mean", True)),
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "tile": _bounded_vector_tile(block_size, reduction_capacity, name="LayerNorm block_size"),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }
