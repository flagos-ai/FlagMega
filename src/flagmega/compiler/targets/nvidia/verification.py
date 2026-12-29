# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check launch, pipeline, and implementation legality for NVIDIA targets."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.passes.tir import memory_synchronization_from_execution_functions
from flagmega.compiler.core.passes.tir.bufferize import plan_memory_synchronization
from flagmega.compiler.targets.nvidia.capability import Sm90Capability
from flagmega.contracts.target import ImplementationCatalog
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, ProducerConsumerRegion, execution_calls_of, kernel_dispatch_of, verify_buffer_plan
from flagmega.ir.bufferization import SYNCHRONIZATION_SCHEMA, MemorySynchronizationPlan


def _verify_sm90_selected_launches(module):
    if module.stage in {"scheduled_tir", "synchronized_tir", "bufferized_tir"}:
        if set(module.execution_function_map) != set(module.function_map):
            raise IRVerificationError(
                "Post-Bufferize TIR requires one ExecutionFunction per graph function.",
                stage=module.stage,
            )
        pipeline_functions = _pipeline_execution_functions(module)
        for function in module.execution_functions:
            fields = function.body.fields
            is_lowered = (
                len(fields) == 1
                and isinstance(fields[0], ProducerConsumerRegion)
            )
            expected = function.name in pipeline_functions
            if module.stage == "bufferized_tir" and expected != is_lowered:
                raise IRVerificationError(
                    f"ExecutionFunction @{function.name} pipeline-region state "
                    "does not match its call graph.",
                    stage=module.stage,
                )
            if module.stage != "bufferized_tir" and is_lowered:
                raise IRVerificationError(
                    f"ExecutionFunction @{function.name} was pipeline-lowered "
                    "before LowerTransferPipelineRegions.",
                    stage=module.stage,
                )


def _verify_sm90_bufferized_runtime(module):
    if module.stage in {"bufferize", "allocated_tir", "scheduled_tir", "synchronized_tir", "bufferized_tir"}:
        plan = verify_buffer_plan(module)
        if module.stage in {"synchronized_tir", "bufferized_tir"}:
            data = module.metadata.get("memory_synchronization")
            if not isinstance(data, Mapping) or data.get("schema") != SYNCHRONIZATION_SCHEMA:
                raise IRVerificationError(
                    f"bufferized_tir requires {SYNCHRONIZATION_SCHEMA} metadata.",
                    stage=module.stage,
                )
            actual = MemorySynchronizationPlan.from_data(data)
            materialized = memory_synchronization_from_execution_functions(
                module
            )
            if materialized != actual:
                raise IRVerificationError(
                    "ExecutionFunction barriers differ from the memory "
                    "synchronization diagnostic plan.",
                    stage=module.stage,
                )
            expected = plan_memory_synchronization(module, plan)
            if actual != expected:
                raise IRVerificationError(
                    "Memory synchronization plan does not match concrete buffer hazards.",
                    stage=module.stage,
                )


def _pipeline_execution_functions(module: IRModule) -> frozenset[str]:
    if module.metadata.get('kernel_program_execution') is not None:
        from flagmega.compiler.core.passes.tir.lowering.lower_transfer_pipeline_regions import (
            _pipeline_execution_functions as native_domains,
        )
        return native_domains(module)
    result = {
        function.name
        for function in module.execution_functions
        if any(
            (
                primitive := module.kernel_callable_map.get(call.callee)
            ) is not None
            and (dispatch := kernel_dispatch_of(primitive)) is not None
            and dispatch.microkernel is not None
            and dispatch.microkernel.transfer_pipeline is not None
            for call in execution_calls_of(function)
        )
    }
    changed = True
    while changed:
        changed = False
        for function in module.execution_functions:
            if function.name in result:
                continue
            if any(call.callee in result for call in execution_calls_of(function)):
                result.add(function.name)
                changed = True
    return frozenset(result)


def _verify_candidate(candidate, capability: Sm90Capability, stage: str) -> None:
    from flagmega.compiler.targets.nvidia.verifier import candidate_requirements

    missing = capability.missing(candidate_requirements(candidate))
    if missing:
        raise IRVerificationError(
            f"SM90 candidate {candidate.id!r} requires unavailable features {missing}.",
            stage=stage,
        )


def _verify_implementation_candidate(
    candidate,
    implementation_model: ImplementationCatalog,
    stage: str,
    *,
    embedded_identity: bool,
) -> None:
    implementation = implementation_model.implementation(candidate.id)
    if implementation is None:
        raise IRVerificationError(
            f"SM90 candidate {candidate.id!r} is absent from the active Triton "
            "implementation model.",
            stage=stage,
        )
    mismatches = _implementation_mismatches(
        candidate, implementation, embedded_identity=embedded_identity
    )
    if mismatches:
        raise IRVerificationError(
            f"SM90 candidate {candidate.id!r} implementation parameters differ "
            f"from the active model: {mismatches}.",
            stage=stage,
        )
    stages = candidate.parameters.get("stages")
    if stages is not None and (
        not isinstance(stages, int)
        or isinstance(stages, bool)
        or stages < 1
        or stages > 8
    ):
        raise IRVerificationError(
            f"SM90 candidate {candidate.id!r} has invalid stage count {stages!r}.",
            stage=stage,
        )
    block_k = candidate.parameters.get("block_k")
    if block_k is not None and (
        not isinstance(block_k, int)
        or isinstance(block_k, bool)
        or block_k <= 0
    ):
        raise IRVerificationError(
            f"SM90 candidate {candidate.id!r} has invalid block_k {block_k!r}.",
            stage=stage,
        )


def _implementation_mismatches(
    value, implementation, *, embedded_identity: bool = True
) -> dict[str, object]:
    from flagmega.ir import KernelDispatch

    if isinstance(value, KernelDispatch):
        microkernel = value.microkernel
        if microkernel is None:
            return {"microkernel": (implementation.id, None)}
        mismatches = {
            "family": (implementation.family, microkernel.family),
            "variant": (implementation.variant, microkernel.variant),
        }
        mismatches = {
            name: pair for name, pair in mismatches.items()
            if pair[0] != pair[1]
        }
        actual_parameters = microkernel.parameters
        actual_facts = microkernel.facts
        actual_requirements = set(microkernel.requires)
        if microkernel.shared_workspaces != implementation.shared_workspaces:
            mismatches["shared_workspaces"] = (
                implementation.shared_workspaces,
                microkernel.shared_workspaces,
            )
        if microkernel.transfer_pipeline != implementation.transfer_pipeline:
            mismatches["transfer_pipeline"] = (
                implementation.transfer_pipeline,
                microkernel.transfer_pipeline,
            )
    else:
        mismatches = {}
        actual_parameters = value.parameters
        actual_facts = value.facts
        actual_requirements = set(_requirements(value.facts.get("requires", ())))
    mismatches.update({
        name: (expected, actual_parameters.get(name))
        for name, expected in implementation.parameters.items()
        if actual_parameters.get(name) != expected
    })
    if embedded_identity and not isinstance(value, KernelDispatch):
        for name, expected in (
            ("family", implementation.family),
            ("variant", implementation.variant),
        ):
            if value.parameters.get(name) != expected:
                mismatches[name] = (expected, value.parameters.get(name))
    missing_requirements = tuple(
        requirement
        for requirement in implementation.requires
        if requirement not in actual_requirements
    )
    if missing_requirements:
        mismatches["requires"] = (implementation.requires, tuple(actual_requirements))
    for name, expected in implementation.facts.items():
        if actual_facts.get(name) != expected:
            mismatches[f"facts.{name}"] = (expected, actual_facts.get(name))
    return mismatches


def _requirements(value) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)
