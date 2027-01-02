# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local tensor transforms and packed layout traversal."""

from collections.abc import Mapping
from math import prod

from flagmega.abi.programs.prefill_projection import prefill_slice_recipe
from flagmega.compiler.core.codegen.categories import register_declared_kernel_family
from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _active_prefix_size,
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _tensor_type,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection import fixed_tensor_tiles as _ftt
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.compiler.core.codegen.triton.layout.single_owner import (
    corex_complete_view,
    corex_g32_diagnostic,
    corex_slice_recipe,
    corex_token_rows,
)
from flagmega.compiler.ops.tensor.codegen.triton.transpose_2d import (
    bind_c220_transpose_2d,
    propose_c220_transpose_2d,
)
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import SBP, DistributedType, Node, get_definition
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.vector_storage import normalize_axes

# Transform families whose C++ body is one strided loop over result elements (tensor_transform).
TASK_LOOP_FAMILIES = frozenset({"slice", "pad", "concat", "broadcast_to"})
TASK_TILE = 4096


@register_triton_candidate_provider
class TensorTransformCandidateProvider:
    op_names = frozenset({
        "tensors.repack",
        'tensors.pad',
        'tensors.slice',
        'tensors.slice_to_shape',
        'tensors.concat',
        'tensors.broadcast_to',
        'tensors.gather',
        'tensors.permute',
    })

    def propose(self, node, context):
        from flagmega.compiler.core.codegen.triton.families.selection.core import (
            TritonCandidateProposal,
            propose_ragged,
        )

        if node.op == "tensors.repack" and not {"lanes", "axis", "axes"}.intersection(node.attrs):
            return None
        family = "slice" if node.op in {"tensors.slice", "tensors.slice_to_shape"} else node.op.removeprefix("tensors.")
        if family == "gather":
            source, indices = (tensor_of(context.module.node_map[value].type) for value in node.inputs)
            if source.rank > 1 and indices.rank == 1:
                return propose_ragged(node, context, "gather_rows", indices.shape[0])
        implementations = context.implementations(family, indexing="local")
        if family == "permute":
            proposal, implementations = propose_c220_transpose_2d(node, context, implementations)
            if proposal is not None:
                return proposal
        if family == "concat":
            result_type = tensor_of(context.module.node_map[node.id].type)
            axis = normalize_axis(node.attrs["axis"], result_type.rank)
            extent = result_type.shape[axis].value
            if extent is not None:
                implementations = tuple(
                    implementation for implementation in implementations
                    if int(implementation.parameters["elements_per_program"]) <= extent
                )
            if not implementations:
                available = context.implementations(family, indexing="local")
                if not available:
                    return None
                implementations = (min(
                    available,
                    key=lambda implementation: int(implementation.parameters["elements_per_program"])), )
        fixed = (
            {"fixed_tensor_tile": _ftt.default_tensor_tile(context)}
            if family in {"slice", "broadcast_to", "concat", "permute"} and _ftt.uses_fixed_tensor_tiles(node, context)
            else {}
        )
        result = tensor_of(node.type)
        mesh = effective_execution_mesh(context.module, node)
        rows, *features = result.shape if result.rank else (None,)
        hardware = getattr(context.target, "hardware", None)
        single_block_type = (
            not isinstance(node.type, DistributedType) or node.type.placement.physical_level_size("b") == 1
        )
        single_gpu_mesh = (
            context.codegen_backend in (None, "triton") and hardware is not None and hardware.execution_model != "simd"
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and single_block_type and mesh in (None, ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic())
        )
        sym_gpu_tiled = single_gpu_mesh and rows is not None and not rows.is_fixed and not corex_g32_diagnostic(context)
        tiled = rows is not None and all(dim.is_fixed for dim in features) and (
            mesh == ExecutionMesh.dynamic() or sym_gpu_tiled
        )
        scalar_elements = (rows * prod(dim.fixed_value for dim in features) * getattr(result.dtype, "lane_count", 1)
                           if tiled else None)
        enable_verify = getattr(context.target, "enable_verify_row_tasks", False)
        base_ragged = {"concat", "broadcast_to", "repack", "pad", "permute"}
        ragged_tasks = tiled and not rows.is_fixed and family in (
            base_ragged | {"slice"} if (mesh == ExecutionMesh.dynamic() or enable_verify) else base_ragged
        )
        use_linear_task_loop = (
            not enable_verify
            and hardware is not None
            and hardware.execution_model == "simt"
            and not hardware.supports("tma")
        )
        if (use_linear_task_loop and not ragged_tasks and mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
                and family in TASK_LOOP_FAMILIES and all(dim.is_fixed for dim in result.shape)):
            # A dynamic call walks its result's elements as independent linear tiles (one CTA each).
            # The template walks scalars: a packed vector element holds lane_count of them.
            elements = prod(dim.fixed_value for dim in result.shape) * getattr(result.dtype, "lane_count", 1)
            fixed = {**fixed, "task_mapping": TaskLaunchRecipe(elements, TASK_TILE, "ordinary").to_data()}
        fixed_families = {"slice", "concat", "broadcast_to", "pad", "permute"}
        fixed_tasks = (not use_linear_task_loop and tiled and rows.is_fixed and scalar_elements.fixed_value >= 2048
                       and family in fixed_families)
        corex_work = _corex_tensor_work(family, node, context)
        corex_slice = (
            family == "slice"
            and not ragged_tasks
            and not fixed
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)))
        )
        source_type = context.module.node_map[node.inputs[0]].type if corex_slice and node.inputs else None
        candidates = []
        for implementation in implementations:
            tile = int(implementation.parameters["elements_per_program"])
            if corex_slice:
                recipe = corex_slice_recipe(node.op, source_type, node.type, tile)
                semantic_parameters = (
                    {"corex_tensor_tiles": True, "task_mapping": recipe.to_data()}
                    if recipe is not None
                    else fixed
                )
            elif corex_work is not None:
                semantic_parameters = {
                    "corex_tensor_tiles": True,
                    "task_mapping": TaskLaunchRecipe(corex_work, tile, "ordinary").to_data(),
                }
            elif fixed_tasks or ragged_tasks:
                task_tile = 512 if fixed_tasks else max(tile, 256)
                recipe = TaskLaunchRecipe(scalar_elements, task_tile, "ordinary").to_data()
                if node.op == "tensors.slice" and (
                    enable_verify or (hardware is not None and hardware.execution_model == "simt")
                ):
                    tuned = prefill_slice_recipe(recipe)
                    if tuned is not None:
                        recipe = tuned.to_data()
                semantic_parameters = {"task_mapping": recipe}
            else:
                semantic_parameters = fixed
            candidates.append(
                context.configure_implementation(implementation, semantic_parameters=semantic_parameters)
            )
        if not candidates:
            return None
        candidates = tuple(sorted(candidates, key=lambda candidate: int(candidate.parameters["elements_per_program"])))
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, node=node,
                                                 portable_fallback=candidates[0].id
                                                 if family == "concat" else f"tir.{family}.portable"))


def _corex_tensor_work(family, node, context):
    if (family not in {"broadcast_to", "concat"} or not corex_g32_diagnostic(context)
            or not corex_complete_view(node.type)):
        return None
    result = tensor_of(node.type)
    if (not result.rank or not corex_token_rows(result.shape[0])
            or not all(dim.is_fixed for dim in result.shape[1:])):
        return None
    rows = result.shape[0]
    lanes = getattr(result.dtype, "lane_count", 1)
    width = prod(dim.fixed_value for dim in result.shape[1:]) * lanes
    if family == "broadcast_to":
        if width == 8192 or (not rows.is_fixed and width in {4, 256, 2048}):
            return rows * width
        return None
    if (result.rank != 2 or width != 8192 or len(node.inputs) != 4
            or normalize_axis(node.attrs["axis"], result.rank) != 1):
        return None
    inputs = tuple(context.module.node_map[value].type for value in node.inputs)
    if all(corex_complete_view(value) and value == inputs[0] for value in inputs):
        # Each program copies the same tile from all four equal-width segments.
        return rows * (width // len(inputs))
    return None


register_declared_kernel_family('tensor_transform', 'tensor')


@register_builtin_family_encoder('pad', 'permute', 'slice', category='tensor')
def tensor_transform_call(raw):
    # The shared call-binding/domain helpers do not depend on an op's indexing
    # semantics. Import lazily because the family registry owns this encoder.
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer, _scalar_local_domain

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    input_abi, output_abi = source["abi"], result["abi"]
    source_type = _tensor_type(input_abi)
    result_type = _tensor_type(output_abi)
    input_tensor, output_tensor = tensor_of(source_type), tensor_of(result_type)
    if input_tensor.dtype != output_tensor.dtype or input_tensor.rank != output_tensor.rank:
        raise CodegenError("Tensor transforms require matching scalar/vector dtype and rank.")
    if raw["semantic_op"] == "tensors.permute" and raw["variant"] == "c220_transpose_2d":
        return bind_c220_transpose_2d(raw, source, result, input_abi, output_abi)
    domain = _scalar_local_domain(output_abi, "offsets", bounded=True)
    coordinates = list(domain["local_coordinates"])
    attrs = raw["semantic_attrs"]
    if raw["semantic_op"] == "tensors.permute":
        definition = get_definition("tensors.permute")
        expected = definition.infer_type((Node("value", "builtin.var", (), source_type),), attrs)
        if expected != result_type:
            raise CodegenError("Permute call ABI disagrees with its inferred axis mapping.")
        axes = attrs["axes"]
        coordinates = [coordinates[axes.index(axis)] for axis in range(input_tensor.rank)]
        masks = []
    else:
        coordinates, masks = _slice_coordinates(raw["semantic_op"], attrs, coordinates, input_abi, output_abi,
                                                source_type, result_type)
    from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import fixed_tensor_partition

    fixed_tile = raw["parameters"].get("fixed_tensor_tile")
    tile = int(raw["parameters"]["elements_per_program"])
    corex_fields = (
        _validate_corex_slice_tiles(raw, source_type, result_type, input_abi, output_abi, tile, fixed_tile)
        if raw["parameters"].get("corex_tensor_tiles") is True
        else {}
    )
    from flagmega.compiler.core.codegen.triton.layout.affine_index import simplify_tiled_affine_offset
    out_tile = fixed_tile or raw["parameters"].get("task_mapping", {}).get("tile_size", tile)
    src_off = emit_local_scalar_offset(
        input_abi, coordinates, lane_coordinate=domain["lane_coordinate"], bounded_vars=domain.get("bounded_vars"))
    return {
        **({"tile_task": True} if "task_mapping" in raw["parameters"] else {}),
        **corex_fields,
        **({"task_partition": fixed_tensor_partition(domain["capacity"], fixed_tile)} if fixed_tile else {}),
        "source": _pointer(source), "result": _pointer(result), "capacity": domain["capacity"],
        **({"active_elements": _active_prefix_size(output_abi, None, scale=output_abi["scalar_lane_count"])}
           if output_abi.get("active_shape_data") else {}),
        "active": domain["active"], "input_active": " & ".join(masks) or "True",
        "source_offset": simplify_tiled_affine_offset(src_off, "offsets", "start", out_tile),
        "result_offset": emit_local_scalar_offset(
            output_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
            bounded_vars=domain.get("bounded_vars")),
        "pad_value": _transform_fill(input_abi, attrs.get("pad_value", 0)), "tile": out_tile,
    }


def _slice_coordinates(op, attrs, coordinates, input_abi, output_abi, source_type, result_type):
    input_tensor, output_tensor = tensor_of(source_type), tensor_of(result_type)
    starts, steps = [0] * input_tensor.rank, [1] * input_tensor.rank
    if op == "tensors.slice":
        for axis, indices in Slice.ranges(input_tensor, attrs):
            starts[axis], steps[axis] = indices.start, indices.step
        for axis in Slice.dynamic_last_axes(input_tensor, attrs):
            starts[axis] = f"({emit_active_extent(input_abi, axis)} - 1)"
    forward_slice = (op in {"tensors.slice", "tensors.slice_to_shape"}
                     and all(step >= 1 for step in steps))
    masks = []
    for axis, (start, step) in enumerate(zip(starts, steps, strict=True)):
        changed = input_tensor.shape[axis] != output_tensor.shape[axis] or start != 0 or step != 1
        if isinstance(source_type, DistributedType) or isinstance(result_type, DistributedType):
            if not isinstance(source_type, DistributedType) or not isinstance(result_type, DistributedType):
                raise CodegenError("Pad/Slice require one explicit distribution on both operands.")
            if (source_type.placement != result_type.placement or source_type.partial != result_type.partial
                    or source_type.axis_policies[axis] != result_type.axis_policies[axis]):
                raise CodegenError("Pad/Slice owner mappings differ; insert explicit Boxing.")
            if changed and source_type.axis_policies[axis] != SBP.broadcast():
                raise CodegenError("Pad/Slice changed axes must be broadcast; insert explicit Boxing.")
        if changed:
            coordinate = f"({start} + ({coordinates[axis]}) * {step})"
            source_dim = input_tensor.shape[axis]
            bound = source_dim.fixed_value if source_dim.is_fixed else emit_active_extent(input_abi, axis)
            extent = output_abi["local_capacity_shape"][axis]
            if forward_slice and isinstance(bound, int) and start >= 0 and start + (extent - 1) * step < bound:
                coordinates[axis] = coordinate
                continue
            mask = f"(({coordinate}) >= 0) & (({coordinate}) < {bound})"
            masks.append(f"({mask})")
            coordinates[axis] = f"tl.where({mask}, {coordinate}, 0)"
    return coordinates, masks


def _validate_corex_slice_tiles(raw, source_type, result_type, input_abi, output_abi, tile, fixed_tile):
    from flagmega.compiler.core.codegen.triton.layout.single_owner import corex_slice_recipe, is_corex_platform

    task_mapping = raw["parameters"].get("task_mapping")
    if (
        not is_corex_platform(raw.get("platform"))
        or raw.get("family") != "slice"
        or raw.get("variant") not in ("portable", "local")
        or fixed_tile is not None
        or input_abi.get("owner_count") != 1
        or output_abi.get("owner_count") != 1
        or int(input_abi.get("pool_scope_stride_bytes", 0)) != 0
        or int(output_abi.get("pool_scope_stride_bytes", 0)) != 0
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
    ):
        raise CodegenError("CoreX slice tiles require a complete ordinary task mapping.")
    try:
        recipe = TaskLaunchRecipe.from_data(task_mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX slice tiles require a complete ordinary task mapping.") from error
    expected = corex_slice_recipe(raw["semantic_op"], source_type, result_type, tile)
    if (
        recipe.program_kind.value != "ordinary"
        or recipe.tile_size != tile
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX slice tiles require a complete ordinary task mapping.")
    return {
        "flat_tensor_tiles": True,
        "tile_task": True,
        "requires_task_launch": True,
        "task_launch_recipe": recipe.to_data(),
    }


def _transform_fill(abi, value):
    # Triton has no integer-to-FP8 cast for a masked load's fill. Floating
    # literals take its supported FP32-to-FP8 conversion; integer buffers keep
    # their exact integral fill, including values beyond FP32's mantissa.
    return float(value) if abi["scalar_dtype"] == "float8_e4m3fn" else value


@register_builtin_family_encoder('repack')
def vector_relayout_call(raw):
    """Realize non-byte-preserving Pack/Unpack as explicit lane permutation.

    Zero-copy cases are removed by TIR lowering before candidate dispatch.
    Repeated axes and existing vector lanes follow Pack/Unpack's type contract,
    including scaled split units; the kernel needs no particular mesh shape.
    """
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer, _scalar_local_domain

    if raw["parameters"].get("corex_tensor_tiles") is True:
        raise CodegenError("CoreX tensor tiles are not supported for Pack/Unpack.")
    source, result = _buffer(raw, "inputs", "value"), _buffer(raw, "outputs", "result")
    input_abi, output_abi = source["abi"], result["abi"]
    source_type, result_type = _tensor_type(input_abi), _tensor_type(output_abi)
    definition = get_definition(raw["semantic_op"])
    attrs = definition.normalize_attrs(raw["semantic_attrs"])
    actual_type = definition.infer_type((Node("source", "builtin.var", (), source_type), ), attrs)
    if actual_type != result_type:
        raise CodegenError("Pack/Unpack call ABI disagrees with its inferred vector/layout contract.")
    packing = "lanes" in attrs
    input_lanes = tuple(input_abi["scalar_lane_shape"])
    output_lanes = tuple(output_abi["scalar_lane_shape"])
    lane_count = len(attrs["lanes"]) if packing else len(input_lanes)
    axes = normalize_axes(attrs.get("axes", (attrs.get("axis", -1), ) * lane_count), tensor_of(source_type).rank)
    lanes = tuple(attrs["lanes"]) if packing else input_lanes[:len(axes)]
    domain = _scalar_local_domain(output_abi, "offsets", bounded=True)
    coordinates = list(domain["local_coordinates"])
    output_lane = domain["lane_coordinate"] or "0"
    if packing:
        for index, (axis, lane) in enumerate(zip(axes, lanes, strict=True)):
            stride = prod(output_lanes[index + 1:])
            digit = f"((({output_lane}) // {stride}) % {lane})"
            coordinates[axis] = f"(({coordinates[axis]}) * {lane} + {digit})"
        source_lane = f"(({output_lane}) % {prod(input_lanes)})" if input_lanes else None
    else:
        digits = [""] * len(lanes)
        for index in reversed(range(len(lanes))):
            axis, lane = axes[index], lanes[index]
            digits[index] = f"(({coordinates[axis]}) % {lane})"
            coordinates[axis] = f"(({coordinates[axis]}) // {lane})"
        source_lane = "0"
        for digit, lane in zip(digits, lanes, strict=True):
            source_lane = f"(({source_lane}) * {lane} + ({digit}))"
        source_lane = f"(({source_lane}) * {prod(output_lanes)} + ({output_lane}))"
    return {
        **({"tile_task": True} if "task_mapping" in raw["parameters"] else {}),
        "source":
        _pointer(source),
        "result":
        _pointer(result),
        "capacity":
        domain["capacity"],
        **({"active_elements": _active_prefix_size(output_abi, None, scale=output_abi["scalar_lane_count"])}
           if output_abi.get("active_shape_data") else {}),
        "active":
        domain["active"],
        "input_active":
        "True",
        "source_offset":
        emit_local_scalar_offset(input_abi, coordinates, lane_coordinate=source_lane,
                                 bounded_vars=domain.get("bounded_vars")),
        "result_offset":
        emit_local_scalar_offset(output_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
                                 bounded_vars=domain.get("bounded_vars")),
        "pad_value":
        _transform_fill(input_abi, 0),
        "tile":
        raw["parameters"].get("task_mapping", {}).get("tile_size", int(raw["parameters"]["elements_per_program"])),
    }


@register_builtin_family_encoder('gather', category='tensor')
def gather_call(raw):
    """Realize a runtime-index gather over owner-local scalar elements.

    Per output element the kernel loads one index on the gather axis and one
    value at the indexed source coordinate; both operands must be broadcast
    across owners (Gather's type contract), so all addresses are local.
    """
    from flagmega.compiler.core.codegen.triton.families.bindings.common import _buffer, _pointer, _scalar_local_domain
    from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    index_buffer = _buffer(raw, "inputs", "indices")
    result = _buffer(raw, "outputs", "result")
    for abi in (source["abi"], index_buffer["abi"], result["abi"]):
        if abi.get("scalar_lane_shape"):
            raise CodegenError("Gather's local implementation gathers scalar (unpacked) elements only.")
    source_type = _tensor_type(source["abi"])
    index_type = _tensor_type(index_buffer["abi"])
    result_type = _tensor_type(result["abi"])
    definition = get_definition("tensors.gather")
    attrs = definition.normalize_attrs(raw["semantic_attrs"])
    actual_type = definition.infer_type(
        (
            Node("value", "builtin.var", (), source_type),
            Node("indices", "builtin.var", (), index_type),
        ), attrs)
    if actual_type != result_type:
        raise CodegenError("Gather call ABI disagrees with its inferred gather contract.")
    domain = _scalar_local_domain(result["abi"], "_fm_offsets", bounded=True)
    axis = normalize_axis(attrs["axis"], tensor_of(source_type).rank)
    index_coordinates = list(domain["local_coordinates"])
    value_coordinates = list(domain["local_coordinates"])
    value_coordinates[axis] = "_fm_source_index"
    return {
        "source":
        _pointer(source),
        "indices":
        _pointer(index_buffer),
        "result":
        _pointer(result),
        "capacity":
        domain["capacity"],
        "active":
        domain["active"],
        **({"active_elements": _active_prefix_size(result["abi"], None)}
           if result["abi"].get("active_shape_data") else {}),
        **({"source_extent": emit_active_extent(source["abi"], axis)}
           if not tensor_of(source_type).shape[axis].is_fixed else {}),
        "index_offset":
        emit_local_scalar_offset(
            index_buffer["abi"], index_coordinates, lane_coordinate=domain["lane_coordinate"],
            bounded_vars=domain.get("bounded_vars")),
        "source_offset": emit_local_scalar_offset(
            source["abi"], value_coordinates, lane_coordinate=domain["lane_coordinate"],
            bounded_vars=domain.get("bounded_vars"),
        ),
        "result_offset": emit_local_scalar_offset(
            result["abi"], domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
            bounded_vars=domain.get("bounded_vars"),
        ),
        "writer_active": _canonical_writer_active(result["abi"]),
        "tile": int(raw["parameters"]["elements_per_program"]),
    }


@register_builtin_family_encoder('gather_rows')
def gather_rows_call(raw):
    source, indices = _buffer(raw, "inputs", "value"), _buffer(raw, "inputs", "indices")
    result = _buffer(raw, "outputs", "result")
    width = prod(_static_shape(result["abi"], "local_capacity_shape")[1:])
    return {
        "source": _pointer(source), "indices": _pointer(indices), "result": _pointer(result), "width": width,
        "tile": min(256, _next_power_of_two(width)), "tokens": emit_active_extent(source["abi"], 0),
        "rows": emit_active_extent(indices["abi"], 0),
    }
