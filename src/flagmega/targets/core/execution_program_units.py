# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution program units."""
from math import prod

from flagmega.abi.formats.iq4_xs_q8_1.contract import ORDINARY_VARIANTS
from flagmega.abi.package.package_plan import task_recipe as task_recipe
from flagmega.abi.programs.routed_experts import NATIVE_FAMILIES, launch_grid
from flagmega.dialects.hardware.nvidia.sm120.ops.gdn_programs import VARIANTS
from flagmega.dialects.hardware.nvidia.sm120.ops.norm_q8_symbols import native_norm_entry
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
        # Boundary planners can introduce a selected kernel in a different
        # owner domain without a user policy annotation. Its typed result
        # fixes those owners; a module default is only an inherited choice.
        def result_placements(value):
            if isinstance(value, DistributedType):
                return (value.placement,)
            if isinstance(value, TupleType):
                return tuple(p for field in value.fields for p in result_placements(field))
            return ()
        placements = result_placements(node.type)
        if placements and all(p == placements[0] for p in placements):
            shape = tuple(size for size, level in zip(placements[0].hierarchy,
                          placements[0].hierarchy_levels, strict=True) if level == 'b') or (1,)
            if mesh.shape != shape:
                mesh = ExecutionMesh.fixed(shape)
    kind = KernelProgramKind(node.metadata.get('kernel_program_kind', module.metadata.get('kernel_program_kind',
        'ordinary' if mesh.kind is ExecutionMeshKind.DYNAMIC else 'persistent')))
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
    dispatch = kernel_dispatch_for_call(module, node)
    parameters = dispatch.parameters if dispatch is not None else node.attrs.get('parameters', {})
    standalone_geometry = (
        parameters.get('family') in ('swiglu_block_scaled_matmul', 'gated_residual_inject')
        or (parameters.get('family') == 'routed_bank_gate_up' and mesh.kind is ExecutionMeshKind.DYNAMIC)
        or parameters.get('variant') == 'prefill_rows'
        or parameters.get('persistent_grid', False)
    )
    phased_qsa = dispatch is not None and dispatch.facts.get('phased_qsa') is True
    default_warps = parameters.get('compute_num_warps') if standalone_geometry or phased_qsa else None
    if parameters.get("variant") in (
        "sm120_prefill", "sm120_chunked_wy", "sm120_token_scan", "sm120_paged_flash", "sm120_hc8_up_collapse",
    ):
        default_warps = parameters["num_warps"]
    warps = node.metadata.get('kernel_num_warps', default_warps)
    if warps is not None and (type(warps) is not int or warps not in (1, 2, 4, 8, 16, 32)):
        raise IRVerificationError('kernel_num_warps must be a supported positive power of two.',
                                  stage=module.stage, node_id=node.id)
    # Task-cut register caps apply after grouping. The direct bank kernel
    # already has an independent program when its execution policy is formed.
    default_maxnreg = dispatch.facts.get('default_maxnreg') if standalone_geometry and dispatch is not None else None
    maxnreg = node.metadata.get('kernel_maxnreg', default_maxnreg)
    if maxnreg is not None and not is_register_budget(maxnreg):
        raise IRVerificationError('kernel_maxnreg must be 255 or a multiple of eight in [8, 256].',
                                  stage=module.stage, node_id=node.id)
    if parameters.get('variant') == 'warp_row_v1':
        if mesh.kind is not ExecutionMeshKind.DYNAMIC or kind is not KernelProgramKind.ORDINARY:
            raise IRVerificationError('warp_row_v1 requires an ordinary dynamic execution mesh.',
                                      stage=module.stage, node_id=node.id)
        return mesh, kind, parameters['num_warps'], parameters['maxnreg'], None, False
    geometry = parameters.get('program_grid')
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
                stage=module.stage,
                node_id=node.id,
            )
    family = dispatch.microkernel.family if dispatch is not None and dispatch.microkernel is not None else None
    if family in NATIVE_FAMILIES:
        return mesh, KernelProgramKind.ORDINARY, 4, None, launch_grid(family, dispatch, node, module.node_map), None
    static_shared = node.metadata.get("kernel_enable_static_shared")
    if parameters.get("variant") in ORDINARY_VARIANTS:
        warps = parameters["num_warps"] if warps is None else warps
        maxnreg = parameters["maxnreg"] if maxnreg is None else maxnreg
        static_shared = parameters["enable_static_shared"] if static_shared is None else static_shared
    if static_shared is not None and type(static_shared) is not bool:
        raise IRVerificationError("kernel_enable_static_shared must be a strict bool.", node_id=node.id)
    return mesh, kind, warps, maxnreg, geometry, static_shared


def _isolated_native(node):

    parameters = node.attrs.get("parameters", {})
    return (parameters.get("family") == "block_fp8" and parameters.get("variant") in ("prefill_mma", "hc8_mma")
             or parameters.get("variant") in (
                 *VARIANTS, "sm120_two_pass", "sm120_prefill",
                 "sm120_chunked_wy", "sm120_token_scan", "sm120_paged_flash",
                 "sm120_hc8_up_collapse",
                 "q4_wmma", "sequence", "prefill_rows", "prefill_tiles", "split_wmma",
                 "inject_norm_rows", "routed_rows", "query_norm_rope", "gated_attention",
                 "gate_dot", "group_routes",
             )
             or parameters.get("family") in {
                 "gqa_decode_attn", "gdn_fused_q8", "paged_attention_split",
                 "rms_qkv_proj", "rope_kv_cache_gqa_decode", "sm90_pdl_gemv",
             }
             or parameters.get("family") in NATIVE_FAMILIES
            or native_norm_entry(parameters) is not None)


def _has_tiled_weight_only_gemv(module, members):
    from flagmega.dialects.hardware.nvidia.sm120.ops.projection_geometry import (
        int8_gemv_task_geometry,
        nvfp4_gemv_task_geometry,
    )
    from flagmega.ir import VectorType

    for node in members:
        parameters = node.attrs.get("parameters", {})
        nvfp4 = parameters.get("nvfp4_gemv", False)
        if not nvfp4 and not parameters.get("int8_chunk_k"):
            continue
        value = module.node_map[node.inputs[0]].type
        source = local_tensor_type(value) if isinstance(value, DistributedType) else value
        output = local_tensor_type(node.type) if isinstance(node.type, DistributedType) else node.type
        owners = node.type.placement.physical_level_size('b') if isinstance(node.type, DistributedType) else 1
        if not all(dim.is_fixed for dim in (*source.shape, *output.shape)):
            continue
        lanes = output.dtype.lanes if isinstance(output.dtype, VectorType) else ()
        rows, width = (dim.fixed_value for dim in output.shape)
        k, width = source.shape[-1].fixed_value, width * prod(lanes)
        if (nvfp4_gemv_task_geometry(rows, width, k) if nvfp4
                else int8_gemv_task_geometry(rows, width, k, owners,
                                             shape_tuning=parameters.get("int8_shape_tuning", False),
                                             reuse_rows=parameters.get("int8_reuse_rows", False),
                                             block_k=node.attrs.get("weight_block_k", 128))):
            return True
    return False


def _root_unit(module, node, kernels, default, function_name=None, *, structured=False):
    from flagmega.targets.core.owner_execution_programs import _region_members

    if node.id in kernels:
        return node.id, _execution_policy(module, node, default), (kernels[node.id],)
    if node.op not in {'tir.call', 'control.for'}:
        return None
    members = _region_members(module, node, kernels)
    if not members:
        raise IRVerificationError('Execution region has no selected call closure.', stage=module.stage, node_id=node.id)
    policies = tuple(_execution_policy(module, member, default) for member in members)
    first = policies[0]
    explicit = node_execution_mesh(node)
    if explicit is not None and any(explicit != policy[0] for policy in policies):
        raise IRVerificationError('Execution region policy differs from its call closure; replan distribution.',
                                  stage=module.stage, node_id=node.id)
    if (structured or first[0].fusion_key is None or any(policy != first for policy in policies[1:])
            or _has_tiled_weight_only_gemv(module, members)
            or any(_isolated_native(member) for member in members)):
        from flagmega.ir.schemas.program_execution import CallInvocation, loop_invocation
        return (loop_invocation(module, node) if node.op == 'control.for'
                else CallInvocation(node.id, str(node.attrs['callee'])))
    # Match the typed For identity used by describe_function_schedule. Preserve
    # the complete region, its backedge and its invocation count; no unrolling.
    identity = f'{function_name or module.entry}.{node.id}_iv' if node.op == 'control.for' else node.id
    return identity, first, members
