# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative execution program units driven by kernel facts and mesh contracts."""

from math import prod

from flagmega.abi.formats.iq4_xs_q8_1.contract import ORDINARY_VARIANTS
from flagmega.abi.package.package_plan import task_recipe as task_recipe
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, TupleType, local_tensor_type
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    ExecutionMeshKind,
    KernelProgramKind,
    effective_execution_mesh,
    node_execution_mesh,
)
from flagmega.ir.schemas.launch_geometry import is_register_budget


def _execution_policy(module, node, default):
    mesh = effective_execution_mesh(module, node) or default
    if node_execution_mesh(node) is None and mesh.kind is ExecutionMeshKind.FIXED:
        def result_placements(value):
            if isinstance(value, DistributedType):
                return (value.placement,)
            if isinstance(value, TupleType):
                return tuple(p for field in value.fields for p in result_placements(field))
            return ()

        placements = result_placements(node.type)
        if placements and all(p == placements[0] for p in placements):
            shape = tuple(
                size for size, level in zip(placements[0].hierarchy, placements[0].hierarchy_levels, strict=True)
                if level == "b"
            ) or (1,)
            if mesh.shape != shape:
                mesh = ExecutionMesh.fixed(shape)
    kind = KernelProgramKind(node.metadata.get(
        "kernel_program_kind",
        module.metadata.get(
            "kernel_program_kind",
            "ordinary" if mesh.kind is ExecutionMeshKind.DYNAMIC else "persistent",
        ),
    ))
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    dispatch = kernel_dispatch_for_call(module, node)
    parameters = dispatch.parameters if dispatch is not None else node.attrs.get("parameters", {})
    facts = dispatch.facts if dispatch is not None else node.attrs.get("facts", {})
    standalone_geometry = bool(
        facts.get("standalone_geometry")
        or (mesh.kind is ExecutionMeshKind.DYNAMIC and facts.get("isolated_launch"))
        or parameters.get("persistent_grid", False)
    )
    phased_qsa = facts.get("phased_qsa") is True
    dynamic_warps = mesh.kind is ExecutionMeshKind.DYNAMIC and "compute_num_warps" in parameters
    default_warps = (
        parameters.get("compute_num_warps") if (standalone_geometry or phased_qsa or dynamic_warps) else None
    )
    if default_warps is None and facts.get("isolated_launch") and "num_warps" in parameters:
        default_warps = parameters["num_warps"]
    warps = node.metadata.get("kernel_num_warps", default_warps)
    if warps is not None and (type(warps) is not int or warps not in (1, 2, 4, 8, 16, 32)):
        raise IRVerificationError(
            "kernel_num_warps must be a supported positive power of two.",
            stage=module.stage, node_id=node.id,
        )
    default_maxnreg = facts.get("default_maxnreg") if standalone_geometry else None
    maxnreg = node.metadata.get("kernel_maxnreg", default_maxnreg)
    if maxnreg is not None and not is_register_budget(maxnreg):
        raise IRVerificationError(
            "kernel_maxnreg must be 255 or a multiple of eight in [8, 256].",
            stage=module.stage, node_id=node.id,
        )
    if parameters.get("variant") == "warp_row_v1":
        if mesh.kind is not ExecutionMeshKind.DYNAMIC or kind is not KernelProgramKind.ORDINARY:
            raise IRVerificationError(
                "warp_row_v1 requires an ordinary dynamic execution mesh.",
                stage=module.stage, node_id=node.id,
            )
        return mesh, kind, parameters["num_warps"], parameters["maxnreg"], None, False
    geometry = parameters.get("program_grid")
    if geometry is not None:
        geometry = tuple(geometry)
        expected = (
            (*mesh.shape, *(1 for _ in range(3 - len(mesh.shape)))) if mesh.kind is ExecutionMeshKind.FIXED else ()
        )
        if (
            len(geometry) != 3
            or any(type(v) is not int or v <= 0 for v in geometry)
            or geometry != expected
            or parameters.get("program_owner_mapping") != "x-fast"
        ):
            raise IRVerificationError(
                "Explicit fixed grid differs from its declared physical mesh/mapping.",
                stage=module.stage, node_id=node.id,
            )
    static_shared = node.metadata.get("kernel_enable_static_shared")
    if parameters.get("variant") in ORDINARY_VARIANTS:
        warps = parameters["num_warps"] if warps is None else warps
        maxnreg = parameters["maxnreg"] if maxnreg is None else maxnreg
        static_shared = parameters["enable_static_shared"] if static_shared is None else static_shared
    if static_shared is not None and type(static_shared) is not bool:
        raise IRVerificationError("kernel_enable_static_shared must be a strict bool.", node_id=node.id)
    return mesh, kind, warps, maxnreg, geometry, static_shared


def _isolated_native(node) -> bool:
    facts = node.attrs.get("facts", {})
    parameters = node.attrs.get("parameters", {})
    return bool(
        facts.get("isolated_launch")
        or default_tir_backend().launch_geometries("native-phase", parameters)
    )


def _has_tiled_weight_only_gemv(module, members):
    from flagmega.ir import VectorType

    for node in members:
        parameters = node.attrs.get("parameters", {})
        nvfp4 = parameters.get("nvfp4_gemv", False)
        if not nvfp4 and not parameters.get("int8_chunk_k"):
            continue
        value = module.node_map[node.inputs[0]].type
        source = local_tensor_type(value) if isinstance(value, DistributedType) else value
        output = local_tensor_type(node.type) if isinstance(node.type, DistributedType) else node.type
        owners = node.type.placement.physical_level_size("b") if isinstance(node.type, DistributedType) else 1
        if not all(dim.is_fixed for dim in (*source.shape, *output.shape)):
            continue
        lanes = output.dtype.lanes if isinstance(output.dtype, VectorType) else ()
        rows, width = (dim.fixed_value for dim in output.shape)
        k, width = source.shape[-1].fixed_value, width * prod(lanes)
        if default_tir_backend().launch_geometries(
            "weight-only-gemv", rows, width, k, owners, parameters, node.attrs,
        ):
            return True
    return False


def _root_unit(module, node, kernels, default, function_name=None, *, structured=False):
    from flagmega.compiler.core.targets.owner_execution_programs import _region_members

    if node.id in kernels:
        return node.id, _execution_policy(module, node, default), (kernels[node.id],)
    if node.op not in {"tir.call", "control.for"}:
        return None
    members = _region_members(module, node, kernels)
    if not members:
        raise IRVerificationError("Execution region has no selected call closure.", stage=module.stage, node_id=node.id)
    policies = tuple(_execution_policy(module, member, default) for member in members)
    first = policies[0]
    explicit = node_execution_mesh(node)
    if explicit is not None and any(explicit != policy[0] for policy in policies):
        raise IRVerificationError(
            "Execution region policy differs from its call closure; replan distribution.",
            stage=module.stage, node_id=node.id,
        )
    if (structured or first[0].fusion_key is None or any(policy != first for policy in policies[1:])
            or _has_tiled_weight_only_gemv(module, members)
            or any(_isolated_native(member) for member in members)):
        from flagmega.ir.schemas.program_execution import CallInvocation, loop_invocation

        return (
            loop_invocation(module, node) if node.op == "control.for"
            else CallInvocation(node.id, str(node.attrs["callee"]))
        )
    identity = f"{function_name or module.entry}.{node.id}_iv" if node.op == "control.for" else node.id
    return identity, first, members
