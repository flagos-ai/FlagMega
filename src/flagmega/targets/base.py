# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target protocol and explicit registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from flagmega.ir import IRModule, Placement, SelectionPoint
from flagmega.rules.ftt.vectorize import VectorizeRuleRegistry as _ftt_VectorizeRuleRegistry
from flagmega.rules.ntt.vectorize import VectorizeRuleRegistry as _ntt_VectorizeRuleRegistry
from flagmega.rules.ftt.vectorize import VectorizeRuleRegistry
from flagmega.passes.auto_distributed import (
    DistributedCandidateProviderRegistry,
    DistributedReshardRealizationPolicy,
)

if TYPE_CHECKING:
    from flagmega.targets.topology import DeviceTopologyProfile


class Target(Protocol):
    name: str
    policy_version: str
    codegen_platform: str
    codegen_architecture: str
    triton_implementation_model: object

    def pre_post_ops_rules(self) -> tuple: ...

    def propose_vectorization(self, module: IRModule) -> IRModule: ...

    def apply_vectorization(self, module: IRModule) -> IRModule: ...

    def register_auto_vectorize_rules(self, registry: VectorizeRuleRegistry) -> None: ...

    def register_pack_propagation_rules(self, registry: VectorizeRuleRegistry) -> None: ...

    def propose_distribution(self, module: IRModule) -> IRModule: ...

    def plan_storage_alignments(self, module: IRModule) -> IRModule: ...

    def apply_distribution(self, module: IRModule) -> IRModule: ...

    def auto_distribute(self, module: IRModule) -> IRModule: ...

    def distributed_placements(self, module: IRModule) -> tuple[Placement, ...]: ...

    def register_auto_distributed_candidate_providers(
        self, registry: DistributedCandidateProviderRegistry,
    ) -> None: ...

    def distributed_reshard_realization_policy(self) -> DistributedReshardRealizationPolicy: ...

    def distributed_reshard_cost_model(self): ...

    def distributed_operation_cost_model(self): ...

    def propose_packing(self, module: IRModule) -> IRModule: ...

    def apply_packing(self, module: IRModule) -> IRModule: ...

    def register_iq4_q8_preparation_passes(self, registry) -> None: ...

    def register_post_auto_packing_passes(self, registry) -> None: ...

    def register_pre_bufferization_passes(self, registry) -> None: ...

    def register_post_synchronization_passes(self, registry) -> None: ...

    def propose_tir(self, module: IRModule) -> IRModule: ...

    def lower_to_tir(self, module: IRModule) -> IRModule: ...

    def propose_microkernels(self, module: IRModule) -> IRModule: ...

    def select_microkernels(self, module: IRModule) -> IRModule: ...

    def plan_launch(self, module: IRModule, kernel_nodes) -> dict[str, object]: ...

    def plan_codegen_package(self, module: IRModule, kernel_nodes) -> dict[str, object]: ...

    def bufferize(self, module: IRModule) -> IRModule: ...

    def with_bufferize_opt_level(self, level: str) -> Target: ...

    def with_placement(self, placement: Placement) -> Target: ...

    def with_topology(self, topology: DeviceTopologyProfile | str) -> Target: ...

    def plan_function_memory(self, module: IRModule) -> IRModule: ...

    def plan_memory_synchronization(self, module: IRModule) -> IRModule: ...

    def add_default_selections(
        self,
        module: IRModule,
        points: tuple[SelectionPoint, ...],
        rationale: str,
        *,
        policy_version: str | None = None,
    ) -> IRModule: ...

    def verify(self, module: IRModule) -> None: ...





_TARGETS: dict[str, Target] = {}
# Alternative graph backends of a registered target name, built on first use:
# (name, backend) -> factory or constructed target.
_TARGET_VARIANTS: dict[tuple[str, str], object] = {}

TARGET_BACKENDS = ("ftt", "ntt")


def register_target(target: Target) -> None:
    if target.name in _TARGETS:
        raise ValueError(f"Target {target.name!r} is already registered.")
    _TARGETS[target.name] = target


def register_target_variant(name: str, backend: str, factory: type) -> None:
    """Register a non-default graph backend for a registered target name.

    ``factory`` is a target class built on first use, so importing the registry
    does not construct every variant. The default target of ``name`` keeps serving
    requests that do not name a backend.
    """
    if backend not in TARGET_BACKENDS:
        raise ValueError(f"Unknown FlagMega target backend {backend!r}; available: {TARGET_BACKENDS}")
    if not isinstance(factory, type):
        raise TypeError("A target variant factory must be a target class.")
    if (name, backend) in _TARGET_VARIANTS:
        raise ValueError(f"Target {name!r} already has a {backend!r} variant.")
    _TARGET_VARIANTS[(name, backend)] = factory


def target_backend_of(target: Target) -> str:
    """The graph backend (``ftt`` or ``ntt``) a target lowers through."""
    return str(getattr(target, "backend_name", "")).removeprefix("py")


def get_target(name: str, backend: str | None = None) -> Target:
    try:
        target = _TARGETS[name]
    except KeyError as error:
        raise ValueError(f"Unknown FlagMega target {name!r}; available: {sorted(_TARGETS)}") from error
    if backend is None or target_backend_of(target) == backend:
        return target
    variant = _TARGET_VARIANTS.get((name, backend))
    if variant is None:
        available = sorted({target_backend_of(target), *(b for n, b in _TARGET_VARIANTS if n == name)})
        raise ValueError(f"Target {name!r} has no {backend!r} backend; available: {available}")
    if isinstance(variant, type):
        variant = variant()
        if variant.name != name or target_backend_of(variant) != backend:
            raise ValueError(f"Target variant factory for {(name, backend)!r} built {variant.name!r} "
                             f"with backend {target_backend_of(variant)!r}.")
        _TARGET_VARIANTS[(name, backend)] = variant
    return variant


def target_names() -> tuple[str, ...]:
    return tuple(sorted(_TARGETS))
