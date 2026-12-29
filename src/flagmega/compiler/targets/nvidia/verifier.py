# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent SM90 legality verifier for candidate and physical target IR."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.abi.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.compiler.core.targets.options import FttTargetOptions
from flagmega.compiler.targets.nvidia.package import sm90_codegen_package_plan
from flagmega.compiler.targets.nvidia.verification import (
    _implementation_mismatches,
    _requirements,
    _verify_candidate,
    _verify_implementation_candidate,
    _verify_sm90_bufferized_runtime,
    _verify_sm90_selected_launches,
)
from flagmega.contracts.target import ImplementationCatalog
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import IRModule, ProducerConsumerRegion, kernel_dispatch_of


def candidate_requirements(candidate) -> tuple[str, ...]:
    return _requirements(candidate.facts.get("requires", ()))


def verify_sm90_module(
    module: IRModule,
    capability,
    *,
    target_name: str,
    policy_version: str,
    target_options: FttTargetOptions,
    implementation_model: ImplementationCatalog,
) -> None:
    points = {point.id: point for point in module.selection_points}
    for point in module.selection_points:
        for candidate in point.candidates:
            _verify_candidate(candidate, capability, module.stage)
            if point.kind in {"tir", "tir_microkernel"}:
                _verify_implementation_candidate(
                    candidate,
                    implementation_model,
                    module.stage,
                    embedded_identity=point.kind == "tir",
                )
    for selection in module.selections:
        point = points[selection.point_id]
        candidate = next(
            candidate
            for candidate in point.candidates
            if candidate.id == selection.candidate_id
        )
        _verify_candidate(candidate, capability, module.stage)
        if point.kind in {"tir", "tir_microkernel"}:
            _verify_implementation_candidate(
                candidate,
                implementation_model,
                module.stage,
                embedded_identity=point.kind == "tir",
            )

    tir_stages = {
        "lower-tir",
        "schedule-kernels",
        "bufferize",
        "selected_tir",
        "canonicalized_tir",
        "aligned_tir",
        "tensor_subspans_lowered",
        "microkernel_candidates",
        "selected_microkernels",
        "packaged_tir",
        "memory_placed_tir",
        "allocated_tir",
        "scheduled_tir",
        "synchronized_tir",
        "bufferized_tir",
    }
    if module.stage in tir_stages:
        _verify_sm90_target_snapshot(
            module, target_name, policy_version, target_options, implementation_model, capability
        )
        launch = module.metadata.get("launch_contract")
        if not isinstance(launch, Mapping):
            raise IRVerificationError("SM90 TIR requires a launch contract.", stage=module.stage)
        num_warps = launch.get("num_warps")
        if (
            not isinstance(num_warps, int)
            or isinstance(num_warps, bool)
            or num_warps <= 0
            or num_warps * capability.warp_size > capability.max_threads_per_block
        ):
            raise IRVerificationError(
                f"SM90 launch num_warps {num_warps!r} exceeds machine limits.",
                stage=module.stage,
            )
        dispatches = tuple(
            dispatch
            for function in (*module.prim_functions, *module.kernel_definitions)
            if (dispatch := kernel_dispatch_of(function)) is not None
        )
        package_is_required = module.stage in {
            "packaged_tir", "memory_placed_tir", "allocated_tir", "scheduled_tir", "synchronized_tir", "bufferized_tir"
        }
        schedule_final = (
            module.stage == "schedule-kernels" and "pending_macro_selection" not in module.metadata
        )
        package_is_required |= schedule_final or module.stage == "bufferize"
        package_is_legacy_available = (
            module.stage == "selected_tir"
            and all(dispatch.microkernel is not None for dispatch in dispatches)
        )
        if package_is_required or package_is_legacy_available:
            package_plan = module.metadata.get("codegen_package_plan")
            expected_package_plan = sm90_codegen_package_plan(
                module,
                selected_kernel_nodes(module),
                capability,
                target_options,
            )
            if package_plan != expected_package_plan:
                raise IRVerificationError(
                    "SM90 codegen package plan differs from the selected TIR implementation set.",
                    stage=module.stage,
                )
        legal_ops = {
            "builtin.var",
            "builtin.weight",
            "builtin.const_asset",
            "builtin.get_item",
            "builtin.none",
            "builtin.tuple",
            "tir.buffer",
            "tir.buffer_view",
            "tir.buffer_subspan",
            "tir.ref_slice",
            "tir.call",
            "tir.scalar_const",
                "control.for",
                "shapes.dim_as_tensor",
                "tir.bank_get",
                "tir.parameter_bank",
        }
        if module.stage not in {"synchronized_tir", "bufferized_tir"}:
            # The logical view is consumed by bufferization and becomes a
            # first-class tir.buffer_view once its MemSpan is known.
            legal_ops.add("distributed.sharded_view")
        illegal = [
            node.id
            for node in module.nodes
            if node.op not in legal_ops
        ]
        if illegal:
            raise IRVerificationError(
                f"SM90 semantic TIR contains non-lowered compute nodes: {illegal}.",
                stage=module.stage,
            )
        for node in module.nodes:
            if node.op == "tir.kernel":
                raise IRVerificationError(
                    "SM90 selected TIR must materialize typed KernelDefinition references.",
                    stage=module.stage,
                    node_id=node.id,
                )
        _verify_sm90_primitive_contracts(module, implementation_model, capability)

        if module.stage in {"allocated_tir", "bufferize"} and module.execution_functions:
            raise IRVerificationError(
                "Execution functions were materialized before their TIR pass.",
                stage=module.stage,
            )
        _verify_sm90_selected_launches(module)

    _verify_sm90_bufferized_runtime(module)


def _verify_sm90_target_snapshot(module, target_name, policy_version, target_options, implementation_model, capability):
    if module.metadata.get("target") != target_name:
        raise IRVerificationError(
            f"SM90 TIR target identity must be {target_name!r}.",
            stage=module.stage,
        )
    if module.metadata.get("target_policy") != policy_version:
        raise IRVerificationError(
            f"SM90 TIR policy must be {policy_version!r}.",
            stage=module.stage,
        )
    options_snapshot = module.metadata.get("target_options")
    try:
        snapshot_options = (
            FttTargetOptions.from_data(options_snapshot)
            if isinstance(options_snapshot, Mapping)
            else None
        )
    except (IRSchemaError, KeyError, TypeError, ValueError) as error:
        raise IRVerificationError(
            "SM90 TIR has an invalid FTT target-options snapshot.",
            stage=module.stage,
        ) from error
    if snapshot_options != target_options:
        raise IRVerificationError(
            "SM90 TIR FTT target-options snapshot differs from the active target.",
            stage=module.stage,
        )
    implementation_snapshot = module.metadata.get("target_implementation_model")
    if implementation_snapshot != implementation_model.snapshot():
        raise IRVerificationError(
            "SM90 TIR implementation-model snapshot differs from the active target.",
            stage=module.stage,
        )
    snapshot = module.metadata.get("target_capability")
    try:
        # Class-agnostic: parse the snapshot with the active capability's own
        # schema (Sm90Capability for NV, AmdCapability for RDNA) so this
        # verifier can serve any FttTargetMachine, not just SM90.
        snapshot_capability = (
            type(capability).from_data(snapshot)
            if isinstance(snapshot, Mapping)
            else None
        )
    except (IRSchemaError, KeyError, TypeError, ValueError) as error:
        raise IRVerificationError(
            "SM90 TIR has an invalid capability snapshot.",
            stage=module.stage,
        ) from error
    if snapshot_capability != capability:
        raise IRVerificationError(
            "SM90 TIR capability snapshot differs from the active target.",
            stage=module.stage,
        )


def _verify_sm90_primitive_contracts(module, implementation_model, capability):
    for function in (*module.prim_functions, *module.kernel_definitions):
        dispatch = kernel_dispatch_of(function)
        if dispatch is None:
            continue
        require_microkernel = module.stage in {
            "selected_microkernels",
            "packaged_tir",
            "memory_placed_tir",
            "allocated_tir",
            "scheduled_tir",
            "synchronized_tir",
            "bufferized_tir",
        }
        require_microkernel |= module.stage == "bufferize" or (
            module.stage == "schedule-kernels" and "pending_macro_selection" not in module.metadata
        )
        if dispatch.microkernel is None and not require_microkernel:
            continue
        if dispatch.microkernel is None:
            raise IRVerificationError(
                f"SM90 PrimFunction @{function.name} has no selected microkernel.",
                stage=module.stage,
            )
        implementation = implementation_model.implementation(
            dispatch.microkernel.implementation
        )
        if implementation is None or _implementation_mismatches(
            dispatch, implementation
        ):
            raise IRVerificationError(
                f"SM90 PrimFunction @{function.name} does not match the active "
                "Triton implementation model.",
                stage=module.stage,
            )
        missing = capability.missing(_requirements(dispatch.facts.get("requires", ())))
        if missing:
            raise IRVerificationError(
                f"SM90 PrimFunction @{function.name} requires unavailable features {missing}.",
                stage=module.stage,
            )
        pipeline = dispatch.microkernel.transfer_pipeline
        body_fields = function.body.fields
        is_lowered = (
            len(body_fields) == 1
            and isinstance(body_fields[0], ProducerConsumerRegion)
        )
        if (module.stage == "bufferized_tir" and pipeline is not None and not is_lowered
                and function.name in module.prim_function_map):
            raise IRVerificationError(
                f"SM90 transfer-pipeline PrimFunction @{function.name} has no "
                "explicit producer/consumer region.",
                stage=module.stage,
            )
        if module.stage != "bufferized_tir" and is_lowered:
            raise IRVerificationError(
                f"SM90 PrimFunction @{function.name} was pipeline-lowered before "
                "the LowerTransferPipelineRegions stage.",
                stage=module.stage,
            )


__all__ = ["candidate_requirements", "verify_sm90_module"]
