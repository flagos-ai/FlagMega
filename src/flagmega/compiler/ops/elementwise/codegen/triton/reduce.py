# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Match and emit owner-local reductions, softmax, and top-k."""

from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _checked_native_views,
    _tensor_type,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.layout.fusion import (
    decode_fusion_attrs,
    emit_body,
    raw_semantics,
    triton_type,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset, emit_scalar_immediate
from flagmega.compiler.core.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.compiler.core.codegen.triton.layout.single_owner import (
    corex_complete_view,
    corex_g32_diagnostic,
    corex_token_rows,
)
from flagmega.errors import CodegenError
from flagmega.ir import Dimension, DType, Node, TupleType
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.math.reduce_sum import ReduceSum
from flagmega.ir.ops.nn.elementwise.softmax import Softmax
from flagmega.ir.ops.tensors.top_k import TopK
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.states.speculative_verify import verify_reduction_rows
from flagmega.ir.types import VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.dim_expr import dim
from flagmega.ir.types.distributed_inference import tensor_of


@register_triton_candidate_provider
class ReductionCandidateProvider:
    op_names = frozenset({"nn.softmax", "math.reduce_sum", "tensors.top_k", "nn.l2_normalization"})

    def propose(self, node, context):
        from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal, _proposal

        family = node.op.split(".", 1)[1]
        if (
            family == "reduce_sum"
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and effective_execution_mesh(context.module, node) in (None, ExecutionMesh.fixed((1,)))
        ):
            source = context.module.node_map[node.inputs[0]].type
            recipe = corex_hc_recipe(source, node.type, node.attrs)
            if recipe is not None:
                impl = context.implementation_model.implementation("tir.reduce_sum.portable")
                return _proposal((context.configure_implementation(
                    impl, semantic_parameters={"corex_hc_tiles": True, "task_mapping": recipe.to_data()},
                ),))
        verify_semantic = verify_row_task_mapping(node, context) if family == "reduce_sum" else {}
        dynamic_row_semantic = {}
        from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind
        mesh = effective_execution_mesh(context.module, node)
        if (
            not verify_semantic
            and not getattr(context.target, "enable_verify_row_tasks", False)
            and getattr(context.target, "hardware", None) is not None
            and context.target.hardware.execution_model == "simt"
            and family == "reduce_sum"
            and mesh is not None
            and mesh.kind is ExecutionMeshKind.DYNAMIC
        ):
            # A dynamic reduction walks its output rows as independent tiles; a warp reduces a row.
            out_tensor = tensor_of(node.type)
            in_tensor = tensor_of(context.module.node_map[node.inputs[0]].type)
            if all(dim.is_fixed for dim in out_tensor.shape) and all(dim.is_fixed for dim in in_tensor.shape):
                def scalars(value):
                    # The template walks scalars: a packed vector element holds lane_count of them.
                    return prod(dim.fixed_value for dim in value.shape) * getattr(value.dtype, "lane_count", 1)
                rows = scalars(out_tensor)
                extent = scalars(in_tensor) // rows
                pt = context.target.hardware.policy_thresholds
                tile_rows = pt.reduce_long_row_tile if extent >= pt.reduce_long_extent_min else pt.reduce_short_row_tile
                dynamic_row_semantic = {
                    "task_mapping": TaskLaunchRecipe(rows, tile_rows, "ordinary").to_data(),
                }
        semantic = verify_semantic or dynamic_row_semantic
        if (
            not semantic
            and context.codegen_backend in (None, "triton")
            and family == "reduce_sum"
            and node.attrs.get("axes")
            and not corex_g32_diagnostic(context)
            and getattr(context.target, "hardware", None) is not None
            and context.target.hardware.execution_model != "simd"
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic())
        ):
            from flagmega.ir import DistributedType

            if isinstance(node.type, DistributedType) and node.type.placement.physical_level_size("b") != 1:
                out_tensor = None
            else:
                out_tensor = tensor_of(node.type)
            in_tensor = tensor_of(context.module.node_map[node.inputs[0]].type) if out_tensor is not None else None
            norm_axes = (
                tuple(normalize_axis(axis, in_tensor.rank) for axis in node.attrs["axes"])
                if in_tensor is not None
                else ()
            )
            if (
                out_tensor is not None
                and in_tensor is not None
                and out_tensor.rank >= 1
                and getattr(out_tensor.dtype, "lane_count", 1) == 1
                and getattr(in_tensor.dtype, "lane_count", 1) == 1
                and not in_tensor.shape[0].is_fixed
                and 0 not in norm_axes
                and all(d.is_fixed for d in in_tensor.shape[1:])
                and all(d.is_fixed for d in out_tensor.shape[1:])
            ):
                extent = prod(in_tensor.shape[a].fixed_value for a in norm_axes)
                outer_factor = prod((d.fixed_value for d in out_tensor.shape[1:]), start=1)
                outer_rows = out_tensor.shape[0] if outer_factor == 1 else out_tensor.shape[0] * outer_factor
                row_tile_sz = 128 if (extent <= 16 and outer_factor >= 128) else 1
                semantic = {
                    "generic_row_tiles": True,
                    "task_mapping": TaskLaunchRecipe(outer_rows, row_tile_sz, "ordinary").to_data(),
                }
        if not semantic and family == "reduce_sum" and node.attrs.get("axes"):
            from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import (
                fixed_row_tile,
                uses_fixed_tensor_tiles,
            )

            if uses_fixed_tensor_tiles(node, context):
                out_tensor = tensor_of(node.type)
                if getattr(out_tensor.dtype, "lane_count", 1) == 1 and all(dim.is_fixed for dim in out_tensor.shape):
                    row_tile = fixed_row_tile(prod(dim.fixed_value for dim in out_tensor.shape), context)
                    if row_tile is not None:
                        semantic = {"fixed_row_tile": row_tile}
        if not semantic and family == "l2_normalization":
            from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import (
                fixed_row_tile,
                uses_fixed_tensor_tiles,
            )
            from flagmega.compiler.ops.norm.codegen.triton.select import _single_owner_multi_cta
            from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization

            out_tensor = tensor_of(node.type)
            attrs = L2Normalization.normalize_attrs(node.attrs)
            norm_axes = {normalize_axis(axis, out_tensor.rank) for axis in attrs["axes"]}
            outer_dims = [out_tensor.shape[i] for i in range(out_tensor.rank) if i not in norm_axes]
            if (
                outer_dims
                and getattr(out_tensor.dtype, "lane_count", 1) == 1
                and all(dim.is_fixed for dim in outer_dims)
            ):
                outer_rows = prod(dim.fixed_value for dim in outer_dims)
                if uses_fixed_tensor_tiles(node, context) or (
                    outer_rows >= 8 and _single_owner_multi_cta(node, context)
                ):
                    row_tile = fixed_row_tile(outer_rows, context)
                    if row_tile is not None:
                        semantic = {"fixed_row_tile": row_tile}
        candidates = tuple(
            context.configure_implementation(implementation, semantic_parameters=semantic)
            for implementation in _local_reduction_implementations(node, context, family, mesh, semantic)
            if not (dynamic_row_semantic or "fixed_row_tile" in semantic or "generic_row_tiles" in semantic)
            or implementation.variant in ("portable", "local"))
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates,
            context.choose_default(family, candidates, node=node, portable_fallback=f"tir.{family}.portable"),
        )


def _local_reduction_implementations(node, context, family, mesh, semantic):
    implementations = context.implementations(family, indexing="local")
    row_tiled = next((impl for impl in implementations if impl.id == "tir.reduce_sum.tiled_rows_short_middle_axis"),
                     None)
    if row_tiled is None:
        return implementations
    if not semantic and mesh is not None and mesh.fixed_size == 1:
        source = tensor_of(context.module.node_map[node.inputs[0]].type)
        output = tensor_of(node.type)
        if (
            source.rank == 3 and source.dtype == output.dtype == DType.FLOAT32
            and all(dim.is_fixed for dim in source.shape)
            and source.shape[0].fixed_value == 1
            and 2 <= source.shape[1].fixed_value <= 16
            and source.shape[2].fixed_value >= 128
            and tuple(normalize_axis(axis, source.rank) for axis in node.attrs["axes"]) == (1,)
        ):
            return (row_tiled,)
    return tuple(impl for impl in implementations if impl.id != row_tiled.id)


def verify_row_task_mapping(node, context):
    from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
    from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    if (not getattr(context.target, "enable_verify_row_tasks", False)
            or context.module.metadata.get(BINDING_KEY, {}).get("role") != SPECULATIVE_VERIFY_ROLE
            or effective_execution_mesh(context.module, node) not in (
                None, ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic(),
            )):
        return {}
    rows = verify_reduction_rows(node, context.module.node_map[node.inputs[0]].type)
    if rows is None:
        return {}
    return {"verify_row_tasks": True, "task_mapping": TaskLaunchRecipe(rows, 1, "ordinary").to_data()}


def corex_hc_recipe(source, result, attrs):
    if not (corex_complete_view(source) and corex_complete_view(result)):
        return None
    source, result = source.tensor, result.tensor
    if (
        source.rank not in (2, 3)
        or source.dtype not in (DType.BFLOAT16, DType.FLOAT32)
        or result.dtype not in (DType.BFLOAT16, DType.FLOAT32)
        or attrs.get("output_lanes", ())
        or not isinstance(attrs.get("keep_dims"), bool)
        or not corex_token_rows(source.shape[0])
        or not all(axis.is_fixed and axis.fixed_value > 0 for axis in source.shape[1:])
    ):
        return None
    raw_axes = attrs.get("axes", ())
    if (
        not raw_axes
        or any(type(axis) is not int or not -source.rank <= axis < source.rank for axis in raw_axes)
    ):
        return None
    axes = tuple(normalize_axis(axis, source.rank) for axis in raw_axes)
    if len(set(axes)) != len(axes) or 0 in axes:
        return None
    keep_dims = attrs["keep_dims"]
    expected_result_shape = tuple(
        dim(1) if axis in axes else extent
        for axis, extent in enumerate(source.shape)
        if keep_dims or axis not in axes
    )
    if result.shape != expected_result_shape:
        return None
    if (
        source.rank == 3
        and tuple(axis.fixed_value for axis in source.shape[1:]) == (4, 2048)
        and axes == (1,)
        and not keep_dims
    ):
        row_tile = 128
    elif axes == (source.rank - 1,) and source.shape[-1].fixed_value >= 128:
        row_tile = 1
    else:
        return None
    outer_factor = prod(
        (source.shape[axis].fixed_value for axis in range(1, source.rank) if axis not in axes),
        start=1,
    )
    work = source.shape[0] if outer_factor == 1 else source.shape[0] * outer_factor
    upper = work.maximum if isinstance(work, Dimension) else work
    if upper is None or upper <= row_tile:
        return None
    return TaskLaunchRecipe(work, row_tile, "ordinary")


@register_builtin_family_encoder('reduce_sum', category='elementwise')
def reduce_sum_call(raw):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_type = _tensor_type(source["abi"])
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if ReduceSum.infer_call_type((Node("source", "builtin.var", (), input_type),), attrs) != _tensor_type(
        result["abi"]
    ):
        raise CodegenError("ReduceSum result ABI disagrees with its local/partial reduction contract.")
    rank = len(source["abi"]["local_capacity_shape"])
    axes = tuple(normalize_axis(axis, rank) for axis in attrs["axes"])
    fixed_row_tile = raw["parameters"].get("fixed_row_tile")
    maximum_tile = int(raw["parameters"]["elements_per_program"])
    if fixed_row_tile is not None and axes:
        maximum_tile = max(maximum_tile, 1024)
    tiled = {}
    if raw["parameters"].get("generic_row_tiles") is True:
        recipe = TaskLaunchRecipe.from_data(raw["parameters"]["task_mapping"])
        tiled = {
            "row_tile_size": recipe.tile_size,
            "task_launch_recipe": recipe.to_data(),
            "requires_task_launch": True,
        }
    elif "corex_hc_tiles" in raw["parameters"] or (
        raw["variant"] in ("portable", "local") and "task_mapping" in raw["parameters"]
    ):
        result_type = _tensor_type(result["abi"])
        recipe = corex_hc_recipe(input_type, result_type, attrs)
        if (
            not raw.get("platform")
            or raw["variant"] not in ("portable", "local")
            or raw["parameters"].get("corex_hc_tiles") is not True
            or recipe is None
            or raw["parameters"].get("task_mapping") != recipe.to_data()
            or maximum_tile < 4
        ):
            raise CodegenError("CoreX HC requires its complete ordinary launch.")
        source_tensor = input_type.tensor
        result_tensor = result_type.tensor
        _checked_native_views(raw, {
            "source": (source, (source_tensor.dtype, (
                source_tensor.shape[0], *(axis.fixed_value for axis in source_tensor.shape[1:])
            ))),
            "result": (result, (result_tensor.dtype, (
                result_tensor.shape[0], *(axis.fixed_value for axis in result_tensor.shape[1:])
            ))),
        }, writable={"result"}, label="CoreX HC", alignment=1, state_aliases=False)
        tiled = {"row_tile_size": recipe.tile_size, "task_launch_recipe": recipe.to_data(),
                 "requires_task_launch": True}
    domain = local_reduction_domain(source["abi"], axes, maximum_tile, lane_wise=True,
                                    dynamic_rows=bool(axes) and raw["variant"] in ("portable", "local")
                                    and bool(raw.get("dynamic_active_prefix", False)))
    if raw["variant"] == "tiled_rows":
        row_tile = int(raw["parameters"]["row_tile"])
        if row_tile <= 0 or row_tile & (row_tile - 1):
            raise CodegenError("A reduction row tile must be a positive power of two.")
        # Spend the existing element budget on independent rows when K is short.
        # Large K retains the original one-row reduction and register footprint.
        row_tile = min(row_tile, 1 << (max(domain["rows"], 1) - 1).bit_length(),
                       int(raw["parameters"]["elements_per_program"]) // domain["tile"])
        src_abi, budget = source["abi"], int(raw["parameters"]["elements_per_program"])
        td = local_reduction_domain(src_abi, axes, budget, row_index="_fm_row[:, None]",
                                    reduction_index="_fm_offsets[None, :]", lane_wise=True)
        cd = local_reduction_domain(src_abi, axes, budget, row_index="_fm_row[None, :]",
                                    reduction_index="_fm_offsets[:, None]", lane_wise=True)
        t_off, c_off = (
            emit_local_scalar_offset(src_abi, d["coordinates"], lane_coordinate=d.get("lane_coordinate"))
            for d in (td, cd)
        )
        tiled = {"row_tile": row_tile, "tiled_active": td["active"], "col_major_tiled_active": cd["active"],
                 "tiled_source_offset": t_off, "col_major_tiled_source_offset": c_off}
    output_coordinates = (tuple("0" if axis in axes else coordinate
                                for axis, coordinate in enumerate(domain["coordinates"]))
                          if attrs["keep_dims"] else domain["outer_coordinates"])
    output_type = tensor_of(_tensor_type(result["abi"]))
    lane_coordinate = domain.get("lane_coordinate")
    if isinstance(output_type.dtype, VectorType) and lane_coordinate is not None and output_coordinates:
        lanes = output_type.dtype.lane_count
        source_lanes = int(source["abi"].get("scalar_lane_count", 1))
        scalar_column = f"(({output_coordinates[-1]}) * {source_lanes} + ({lane_coordinate}))"
        output_coordinates = (*output_coordinates[:-1], f"(({scalar_column}) // {lanes})")
        lane_coordinate = f"(({scalar_column}) % {lanes})"
    elif isinstance(output_type.dtype, VectorType) and lane_coordinate is None:
        lanes = output_type.dtype.lane_count
        scalar_column = output_coordinates[-1]
        output_coordinates = (*output_coordinates[:-1], f"(({scalar_column}) // {lanes})")
        if lanes > 1:
            lane_coordinate = f"(({scalar_column}) % {lanes})"
    scalar = source["abi"]["storage"] == "scalar"
    scalar_value = None
    if scalar:
        scalar_value = (emit_scalar_immediate(source["abi"], source["runtime_argument"])
                        if source["runtime_value_kind"] == "immediate" else source["runtime_argument"])
    program = {}
    if has_ops(attrs):
        _, base, _ = raw_semantics(raw)
        body = attrs.get("pre_ops", {}).get("value")
        pre, value = emit_body(body, "_fm_values", "_fm_sum_pre")
        identity, identity_value = emit_body(body, "_fm_accumulator", "_fm_sum_identity_pre")
        post, post_value = emit_body(next(iter(attrs.get("post_ops", ())), None),
                                    f"(_fm_accumulator).to({triton_type(base.type)})", "_fm_sum_post")
        program = {"fusion_pre_lines": pre, "fusion_pre_value": value,
                   "fusion_identity_lines": identity, "fusion_identity_value": identity_value,
                   "fusion_post_lines": post, "fusion_post_value": post_value}
    if fixed_row_tile is not None and axes and domain["rows"] > fixed_row_tile:
        from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import fixed_row_partition

        tiled = {**tiled, "task_partition": fixed_row_partition(domain["rows"], fixed_row_tile)}
    if (
        raw["parameters"].get("generic_row_tiles") is True
        and tiled.get("row_tile_size", 1) > 1
        and domain["capacity"] <= 16
        and not scalar
        and not isinstance(output_type.dtype, VectorType)
        and int(source["abi"].get("scalar_lane_count", 1)) == 1
    ):
        vec_domain = local_reduction_domain(
            source["abi"], axes, maximum_tile,
            row_index="_fm_row[:, None]", reduction_index="_fm_offsets[None, :]",
            lane_wise=True, dynamic_rows=bool(raw.get("dynamic_active_prefix", False)),
        )
        vec_out_coords = (
            tuple("0" if axis in axes else coord for axis, coord in enumerate(domain["coordinates"]))
            if attrs["keep_dims"]
            else domain["outer_coordinates"]
        )
        tiled = {
            **tiled,
            "vec_row_tile": tiled["row_tile_size"],
            "vec_active": vec_domain["active"],
            "vec_outer_active": domain["outer_active"],
            "vec_source_offset": emit_local_scalar_offset(
                source["abi"], vec_domain["coordinates"], lane_coordinate=vec_domain.get("lane_coordinate"),
            ),
            "vec_result_offset": emit_local_scalar_offset(
                result["abi"], vec_out_coords, lane_coordinate=lane_coordinate,
            ),
        }
    return {
        **program,
        **domain,
        **tiled,
        "identity": not axes,
        "identity_tile": min(maximum_tile, 1 << (max(domain["rows"], 1) - 1).bit_length()) if not axes else 1,
        "scalar_value": scalar_value,
        "source": None if scalar else _pointer(source),
        "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"],
                                                   lane_coordinate=domain.get("lane_coordinate")),
        "result": _pointer(result),
        "result_offset": emit_local_scalar_offset(result["abi"], output_coordinates, lane_coordinate=lane_coordinate),
        "writer_active": _canonical_writer_active(result["abi"]),
    }


@register_builtin_family_encoder('softmax', category='elementwise')
def softmax_call(raw):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_type = _tensor_type(source["abi"])
    from flagmega.compiler.core.codegen.triton.layout.fusion import decode_fusion_attrs, softmax_program
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if Softmax.infer_type((Node("source", "builtin.var", (), input_type), ), attrs) != _tensor_type(result["abi"]):
        raise CodegenError("Softmax result ABI disagrees with its materialized axis contract.")
    axis = normalize_axis(attrs["axis"], len(source["abi"]["local_capacity_shape"]))
    domain = local_reduction_domain(source["abi"], (axis, ), int(raw["parameters"]["elements_per_program"]),
                                    dynamic_rows=bool(raw.get("dynamic_active_prefix", False)))
    return {
        **softmax_program(raw),
        "causal": attrs.get("causal", False),
        "query_index": domain["coordinates"][0],
        **domain,
        "source": _pointer(source),
        "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
        "result": _pointer(result),
        "result_offset": emit_local_scalar_offset(result["abi"], domain["coordinates"]),
        "writer_active": _canonical_writer_active(result["abi"]),
    }


@register_builtin_family_encoder('top_k', category='elementwise')
def top_k_call(raw):
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    values = _buffer(raw, "outputs", "result_0")
    indices = _buffer(raw, "outputs", "result_1")
    attrs = raw["semantic_attrs"]
    result_type = TupleType((_tensor_type(values["abi"]), _tensor_type(indices["abi"])))
    if TopK.infer_type((Node("source", "builtin.var", (), _tensor_type(source["abi"])), ), attrs) != result_type:
        raise CodegenError("TopK tuple ABI disagrees with its materialized selection-axis contract.")
    axis = normalize_axis(attrs["axis"], len(source["abi"]["local_capacity_shape"]))
    domain = local_reduction_domain(source["abi"], (axis, ), int(raw["parameters"]["elements_per_program"]),
                                    dynamic_rows=bool(raw.get("dynamic_active_prefix", False)))
    floating = source["abi"]["scalar_dtype"] in {"float32", "bfloat16"}
    scalar_type = "tl.float32" if floating else f"tl.{source['abi']['scalar_dtype']}"
    if floating:
        sentinel = '-float("inf")' if attrs["largest"] else 'float("inf")'
    else:
        bits = int(source["abi"]["scalar_itemsize"]) * 8
        sentinel = str(-(2**(bits - 1)) if attrs["largest"] else 2**(bits - 1) - 1)
    winner_coordinates = list(domain["coordinates"])
    winner_coordinates[axis] = "_fm_winner_index"
    output_coordinates = list(domain["coordinates"])
    output_coordinates[axis] = "_fm_selection"
    return {
        **domain,
        "k": attrs["k"],
        "largest": attrs["largest"],
        "scalar_type": scalar_type,
        "sentinel": sentinel,
        "source": _pointer(source),
        "values_pointer": _pointer(values),
        "indices_pointer": _pointer(indices),
        "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
        "winner_offset": emit_local_scalar_offset(source["abi"], winner_coordinates),
        "values_offset": emit_local_scalar_offset(values["abi"], output_coordinates),
        "indices_offset": emit_local_scalar_offset(indices["abi"], output_coordinates),
        "values_active": _canonical_writer_active(values["abi"]),
        "indices_active": _canonical_writer_active(indices["abi"]),
    }
