# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local pointwise kernel selection and emission."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from flagmega.abi.package.vectorization import (
    ELEMENTWISE_OP_NAMES,
    NATIVE_ELEMENTWISE_OP_NAMES,
    configured_vector_schedule,
    elementwise_work_size,
    vectorization_contract,
)
from flagmega.codegen.triton.families.bindings.common import (
    _active_prefix_size,
    _buffer,
    _pointer,
    _scalar_expression,
    _tensor_type,
    _triton_dtype,
)
from flagmega.codegen.triton.families.bindings.distributed.boxing import _canonical_writer_active
from flagmega.codegen.triton.families.fixed_tensor_tiles import default_tensor_tile, uses_fixed_tensor_tiles
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.layout.physical_access import (
    emit_local_scalar_offset,
    emit_triton_scalar_type,
    simplify_active_predicate,
)
from flagmega.codegen.triton.layout.single_owner import corex_elementwise_recipe, corex_g32_diagnostic
from flagmega.codegen.triton.scheduler import ScheduleConfig
from flagmega.codegen.triton.synthesizer import TemplateRecipe
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE
from flagmega.ir.types.distributed_inference import tensor_of

from .layout.elementwise import _elementwise_domain, _elementwise_operand_access

if TYPE_CHECKING:
    from flagmega.codegen.triton.families.selection.core import TritonCandidateContext, TritonCandidateProposal


class ElementwiseCandidateProvider:
    op_names = ELEMENTWISE_OP_NAMES | NATIVE_ELEMENTWISE_OP_NAMES

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.families.selection.core import _default_proposal

        contract = vectorization_contract(node)
        semantic_op = _elementwise_semantic_op(node)
        mesh = effective_execution_mesh(context.module, node)
        dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
        fixed = uses_fixed_tensor_tiles(node, context)
        single_owner = mesh is not None and mesh.shape == (1,) and mesh.mapping == "row_major"
        shape = tensor_of(node.type).shape
        verify = (getattr(context.target, "enable_verify_row_tasks", False)
                  and context.module.metadata.get(BINDING_KEY, {}).get("role") == SPECULATIVE_VERIFY_ROLE
                  and shape and shape[0].value == 8 and all(dim.is_fixed for dim in shape))
        work_size = elementwise_work_size(tensor_of(node.type), contract) if verify else 0
        verify_tasks = dynamic and work_size >= 2048
        verify_add = single_owner and semantic_op == "math.add" and work_size == 8 * 2048
        fixed_tile = 256 if verify_add else default_tensor_tile(context) if fixed else None
        task_mapping = (TaskLaunchRecipe(work_size, 256, "ordinary").to_data() if verify_tasks else {
            "schema": "flagmega.independent-linear-tiles/v1",
            "program_kind": node.metadata.get("kernel_program_kind", "ordinary"),
            "max_ctas": node.metadata.get("kernel_max_ctas"),
            "ctas_per_sm": node.metadata.get("kernel_ctas_per_sm", 1),
        })
        corex_eligible = (
            not dynamic
            and fixed_tile is None
            and corex_g32_diagnostic(context)
            and node.metadata.get("kernel_program_kind") in (None, "ordinary")
            and mesh in (None, ExecutionMesh.fixed((1,)))
        )
        input_types = tuple(context.module.node_map[value].type for value in node.inputs) if corex_eligible else ()
        candidates = []
        wide_scalar_tile = (
            1024
            if (
                single_owner
                and fixed_tile is None
                and not dynamic
                and not verify_add
                and not verify_tasks
                and contract["kind"] == "scalar"
                and all(dim.is_fixed for dim in shape)
                and elementwise_work_size(tensor_of(node.type), contract) >= 1024
            )
            else None
        )
        for implementation in context.implementations(
            "elementwise",
            semantic_op=semantic_op,
            vectorization_kind=contract["kind"],
        ):
            schedule = _elementwise_vector_schedule(
                contract, implementation.parameters,
                tile=256 if verify_add or verify_tasks else wide_scalar_tile,
            )
            recipe = (
                corex_elementwise_recipe(
                    semantic_op,
                    node.type,
                    input_types,
                    contract,
                    int(schedule["physical"]["elements_per_program"]),
                )
                if corex_eligible
                else None
            )
            candidates.append(
                context.configure_implementation(
                    implementation,
                    semantic_parameters={
                        "vector_schedule": schedule,
                        **({"fixed_tensor_tile": fixed_tile} if fixed_tile is not None else {}),
                        **({"task_mapping": task_mapping} if dynamic else {}),
                        **(
                            {
                                "corex_elementwise_tiles": True,
                                "task_mapping": recipe.to_data(),
                            }
                            if recipe is not None
                            else {}
                        ),
                    },
                )
            )
        return _default_proposal(context, node, "elementwise", tuple(candidates))


def _elementwise_semantic_op(node: Node) -> str:
    if node.op == "math.vectorized_binary":
        return f"math.{node.attrs['binary_op']}"
    if node.op == "math.vectorized_unary":
        return f"math.{node.attrs['unary_op']}"
    return node.op


def _elementwise_vector_schedule(contract, parameters, *, tile=None):
    if tile is not None:
        elements = tile
    elif contract["kind"] == "scalar":
        elements = int(parameters["elements_per_program"])
    else:
        elements = int(contract["lane_count"]) * int(parameters["vector_groups"])
        # Triton tensor ranges require a power-of-two scalar tile. The lane
        # representation itself need not have a power-of-two payload; address
        # each scalar using its full lane coordinate and mask the final tile.
        elements = 1 << (elements - 1).bit_length()
    geometry = ScheduleConfig("pointwise", 1, elements, 1)
    return configured_vector_schedule(
        contract,
        lowering="packed_axes",
        elements_per_program=geometry.block_n,
    )


def tile_implementations() -> tuple[TritonImplementation, ...]:
    return tuple(
        TritonImplementation(
            f"tir.elementwise.{variant}{suffix}",
            "elementwise",
            variant,
            {"elements_per_program": 256} if kind == "scalar" else {"vector_groups": 32},
            {"semantic_op": op, "vectorization_kind": kind},
            facts={"portable_triton": True},
        )
        for variant, op in (
            ("add", "math.add"), ("mul", "math.mul"), ("silu", "math.silu"), ("cast", "tensors.cast"),
        )
        for kind, suffix in (("scalar", ".scalar"), ("axes", ""), ("typed_elements", ".typed"))
        if kind != "typed_elements" or variant == "cast"
    )


def portable_router_elementwise_implementations() -> tuple[TritonImplementation, ...]:
    """Owner-local division/sigmoid, including typed-vector sigmoid schedules."""
    return tuple(
        TritonImplementation(
            f"tir.elementwise.{variant}.{kind}",
            "elementwise",
            variant,
            {"elements_per_program": 128} if kind == "scalar" else {"vector_groups": 32},
            {"semantic_op": f"math.{variant}", "vectorization_kind": kind},
            facts={"portable_triton": True},
        )
        for variant, kind in (
            ("clamp", "scalar"),
            ("div", "scalar"),
            ("exp", "scalar"),
            ("exp", "axes"),
            ("sigmoid", "scalar"),
            ("sigmoid", "axes"),
            ("signed_root_sigmoid", "scalar"),
            ("scale", "scalar"),
        )
    )


def _elementwise_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_tensor_partition

    variant = str(raw.get("variant", raw.get("parameters", {}).get("variant", "")))
    binary = variant in {"add", "mul", "div"}
    lhs = _buffer(raw, "inputs", "lhs" if binary else "value")
    rhs = _buffer(raw, "inputs", "rhs") if binary else None
    lhs_is_scalar = lhs["abi"].get("storage") == "scalar"
    rhs_is_scalar = rhs is not None and rhs["abi"].get("storage") == "scalar"
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    schedule = raw["parameters"]["vector_schedule"]
    physical = schedule.get("physical", {}) if isinstance(schedule, Mapping) else {}
    domain = _elementwise_domain(result_abi, schedule, "local_offsets")
    lhs_offset, lhs_active = _elementwise_operand_access(
        lhs["abi"], result_abi, domain, raw, operand='lhs' if binary else 'value'
    )
    if rhs is None:
        rhs_offset = None
        rhs_active = "True"
    else:
        rhs_offset, rhs_active = _elementwise_operand_access(
            rhs["abi"], result_abi, domain, raw, operand='rhs'
        )
    # Canonical storage is shared across broadcast owners. In-place outputs
    # require a single reader/writer, not redundant read-modify-write kernels.
    attrs = raw.get('semantic_attrs', {})
    lhs_padding = attrs.get('lhs_pack', {}).get('padding', {})
    rhs_padding = attrs.get('rhs_pack', {}).get('padding', {})
    read_predicates = () if lhs_padding or rhs_padding else (lhs_active, rhs_active)
    active = simplify_active_predicate(" & ".join(
        f"({value})" for value in (domain["active"], *read_predicates, _canonical_writer_active(result_abi))
    ), bounded_vars=domain["bounded_vars"], _truncating=True)
    from flagmega.codegen.triton.layout.fusion import elementwise_program
    from flagmega.ir.fusion.op_fusion import has_ops
    fusion_lines, fusion_value = elementwise_program(raw) if has_ops(raw.get("semantic_attrs", {})) else ((), "")
    task_mapping = raw['parameters'].get('task_mapping')
    recipe = None
    if task_mapping is not None:
        from flagmega.abi.package.package_plan import task_recipe

        recipe = task_recipe(raw["parameters"], _tensor_type(result_abi), node_id=raw["call"])
    fixed_tile = raw["parameters"].get("fixed_tensor_tile")
    tile = int(physical["elements_per_program"])
    corex_tiles = raw["parameters"].get("corex_elementwise_tiles") is True
    if corex_tiles:
        _validate_corex_elementwise_tiles(
            raw, variant, lhs, rhs, result_abi, schedule, tile, fixed_tile, recipe
        )
    return {
        **({"task_partition": fixed_tensor_partition(domain["capacity"], fixed_tile)} if fixed_tile else {}),
        **({"flat_elementwise_tiles": True, "requires_task_launch": True} if corex_tiles else {}),
        "fusion_lines":
        fusion_lines,
        "fusion_value":
        fusion_value,
        "minimum": attrs.get("minimum", '-float("inf")'),
        "maximum": attrs.get("maximum", 'float("inf")'),
        "math_mode":
        raw.get("semantic_attrs", {}).get("math_mode", "fast"),
        "floor_epsilon":
        float(raw.get("semantic_attrs", {}).get("floor_epsilon", 1e-6)),
        "scale":
        float(raw.get("semantic_attrs", {}).get("scale", 1.0)),
        "lhs":
        _scalar_expression(lhs) if lhs_is_scalar else _pointer(lhs),
        "lhs_scalar_type":
        emit_triton_scalar_type(str(lhs["abi"]["scalar_dtype"])) if lhs_is_scalar else None,
        "rhs": (_scalar_expression(rhs) if rhs_is_scalar else _pointer(rhs)) if rhs is not None else None,
        "rhs_scalar_type":
        emit_triton_scalar_type(str(rhs["abi"]["scalar_dtype"])) if rhs_is_scalar else None,
        "result":
        _pointer(result),
        "local_capacity":
        domain["capacity"],
        **({"active_elements": _active_prefix_size(result_abi, None, scale=result_abi["scalar_lane_count"])}
           if result_abi.get("active_shape_data") and domain["padded_shape"] == domain["logical_shape"] else {}),
        "logical_capacity":
        domain["logical_capacity"],
        "logical_shape":
        domain["logical_shape"],
        "padded_shape":
        domain["padded_shape"],
        "vector_axes":
        domain["vector_axes"],
        "active":
        active,
        "lhs_offset":
        lhs_offset,
        "rhs_offset":
        rhs_offset,
        'lhs_read_active':
        lhs_active,
        'rhs_read_active':
        rhs_active,
        'lhs_other':
        lhs_padding.get('pad_value', 0.0),
        'rhs_other':
        rhs_padding.get('pad_value', 0.0),
        "result_offset":
        emit_local_scalar_offset(
            result_abi,
            domain["local_coordinates"],
            lane_coordinate=domain.get("lane_coordinate"),
            bounded_vars=domain["bounded_vars"],
        ),
        "tile": fixed_tile or tile,
        **({'task_launch_recipe': recipe.to_data()} if recipe is not None else {}),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _validate_corex_elementwise_tiles(raw, variant, lhs, rhs, result_abi, schedule, tile, fixed_tile, recipe):
    from flagmega.codegen.triton.layout.single_owner import corex_elementwise_recipe, is_corex_platform

    semantic_op = "tensors.cast" if variant == "cast" else f"math.{variant}"
    input_types = (
        (_tensor_type(lhs["abi"]),)
        if rhs is None
        else (_tensor_type(lhs["abi"]), _tensor_type(rhs["abi"]))
    )
    contract = schedule.get("contract") if isinstance(schedule, Mapping) else None
    task_mapping = raw["parameters"].get("task_mapping")
    expected = corex_elementwise_recipe(semantic_op, _tensor_type(result_abi), input_types, contract, tile)
    if (
        not is_corex_platform(raw.get("platform"))
        or fixed_tile is not None
        or variant not in {"add", "mul", "sigmoid", "cast"}
        or not isinstance(task_mapping, Mapping)
        or "work_size" not in task_mapping
        or recipe is None
        or recipe.program_kind.value != "ordinary"
        or recipe.tile_size != tile
        or expected is None
        or expected != recipe
    ):
        raise CodegenError("CoreX elementwise tiles require a complete ordinary task mapping.")


# Standalone kernel ABI and arithmetic. Final TIR calls additionally use
# operand-specific layout and task information projected by _elementwise_call.
_POINTWISE = {
    "add": ("lhs, rhs", "", ()),
    "mul": ("lhs, rhs", "", ()),
    "div": ("lhs, rhs", "", ()),
    "cast": ("source", ", output_type: tl.constexpr", ()),
    "clamp": ("source", ", minimum: tl.constexpr, maximum: tl.constexpr",
              ("tl.minimum(tl.maximum(value, minimum), maximum)",)),
    "scale": ("source", ", scale: tl.constexpr", ("value * scale",)),
    "exp": ("source", "", ("tl.exp(value)",)),
    "sigmoid": ("source", "", ("tl.sigmoid(value)",)),
    "silu": ("source", "", ("value * tl.sigmoid(value)",)),
    "signed_root_sigmoid": ("source", ", floor_epsilon: tl.constexpr = 1e-6", (
        "mag = tl.sqrt(tl.maximum(tl.abs(value), floor_epsilon))",
        "signed = tl.where(value > 0.0, mag, tl.where(value < 0.0, -mag, 0.0))",
        "tl.sigmoid(signed)",
    )),
}


def template_recipes() -> dict[str, TemplateRecipe]:
    return {
        f"kernels/elementwise/elementwise/{variant}.py.jinja": TemplateRecipe(
            "families/templates/elementwise.py.jinja",
            {"elementwise_variant": variant, "inputs": inputs,
             "extra_parameters": extra_parameters, "arithmetic": arithmetic},
        )
        for variant, (inputs, extra_parameters, arithmetic) in _POINTWISE.items()
    }
